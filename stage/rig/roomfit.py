"""The room in 3D, measured: the projector's and the webcam's lenses, where the webcam stood, and how far away every lit place is.

One scan says which projector pixel lights each webcam pixel. From two or more places the same projector pixels are seen again, and then only one
set of lenses and places explains them all: each projector pixel is a ray from the projector's lens, and every webcam that sees its light must
agree how far along that ray it lands. `solve` finds the lenses, the places and those distances together. Nothing is known before, not even a lens.

What the views cannot say, no arithmetic can: too few, too much alike, or one flat wall. `solve` refuses then (`TooLittle`, with the reason).

World: the projector's lens is the origin, x right, y down, z forward; lengths are in units of the first webcam's distance until something is
measured with a tape (`scaled`). Numbers are pixels of the projector's picture and of the photo."""
from typing import NamedTuple

import numpy as np

from .lens import Lens
from .planes import gather, joined, planes

CELL = 24                      # projector px: one place of the fit
SOFT = 0.35                    # photo px: beyond this an error counts less and less
FEW = 150                      # places two views must share
FLAT = 0.96                    # share of the places one flat surface explains: then there is nothing to measure depth by
ALIKE = 3.0                    # degrees between the rays: nearer together the distances are guesses
APART = 6.0                    # degrees between two webcam places, seen from the room. Real scans 0.7 apart gave lenses from 1034 to 1416 px and
                               # were sure of it; those 23 apart gave 1300 to 1314
SQUARE = 5.0                   # degrees: walls that meet this nearly at right angles are taken to be meant so
FIRST_P, FIRST_ROW, FIRST_C = (0.55, 0.75, 1.0, 1.4, 2.0, 3.0), (-0.4, 0.0, 0.5, 1.0, 1.4), (0.6, 0.75, 0.95)


class TooLittle(ValueError):
    """The scans cannot tell; the text says why and what would help."""


class Camera(NamedTuple):
    focal: float               # photo px
    bend: float                # x (1 + bend r^2), r in focal lengths
    R: object                  # world -> camera
    at: object                 # its place in the world
    size: tuple

    def pixel(self, X):
        q = (np.asarray(X, float) - self.at) @ self.R.T
        u = q[..., :2] / q[..., 2:]
        return u * (1 + self.bend * (u ** 2).sum(-1, keepdims=True)) * self.focal + np.array(self.size) / 2

    def rays(self, p):
        """Directions in the world of photo places."""
        q = (np.asarray(p, float) - np.array(self.size) / 2) / self.focal
        u = q
        for _ in range(12):
            u = q / (1 + self.bend * (u ** 2).sum(-1, keepdims=True))
        return np.concatenate([u, np.ones(u.shape[:-1] + (1,))], -1) @ self.R


class Projector(NamedTuple):
    focal: float
    centre: tuple
    size: tuple

    def pixel(self, X):
        X = np.asarray(X, float)
        return X[..., :2] / X[..., 2:] * self.focal + np.array(self.centre)

    def rays(self, p):
        """(x, y, 1) for places of its picture: times a depth, a point of the room."""
        q = (np.asarray(p, float) - np.array(self.centre)) / self.focal
        return np.concatenate([q, np.ones(q.shape[:-1] + (1,))], -1)


def _turn(w):
    a = np.linalg.norm(w)
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + k if a < 1e-9 else np.eye(3) + np.sin(a) / a * k + (1 - np.cos(a)) / a ** 2 * k @ k


def _unturn(R):
    import cv2
    return cv2.Rodrigues(np.asarray(R, float))[0].ravel()


class _Fit:
    """All places at once: the unknowns are log focals, the row the projector's lens looks at, a bend, six numbers a view, one inverse depth a place."""

    def __init__(self, obs, sizes, psize):
        # obs: [(place number, its projector px, photo px)] by view
        self.obs, self.sizes, self.psize = obs, sizes, psize
        self.kinds = sorted(set(sizes))                               # one lens for all photos of the same size
        self.kind = [self.kinds.index(s) for s in sizes]
        self.n = 1 + max(int(o[0].max()) for o in obs)
        self.view = np.concatenate([np.full(len(o[0]), i) for i, o in enumerate(obs)])
        self.at = np.concatenate([o[0] for o in obs])
        self.p = np.concatenate([o[1] for o in obs])
        self.c = np.concatenate([o[2] for o in obs]) - np.array([np.array(sizes[i]) / 2 for i in range(len(obs))])[self.view]
        self.head = 2 + 2 * len(self.kinds)

    def pack(self, fp, row, lenses, poses):
        return np.concatenate([[np.log(fp / self.psize[0]), row / self.psize[1]], *[[np.log(f / k[0]), b] for (f, b), k in zip(lenses, self.kinds)],
                               *[np.concatenate([_unturn(R), C]) for R, C in poses]])

    def unpack(self, x):
        P = Projector(float(np.exp(x[0]) * self.psize[0]), (self.psize[0] / 2, float(x[1] * self.psize[1])), tuple(self.psize))
        cams = []
        for i, k in enumerate(self.kind):
            v = x[self.head + 6 * i:self.head + 6 * i + 6]
            cams.append(Camera(float(np.exp(x[2 + 2 * k]) * self.kinds[k][0]), float(x[3 + 2 * k]), _turn(v[:3]), v[3:].copy(), self.sizes[i]))
        return P, cams

    def errors(self, x, near):
        """Photo px, (observations, 2). near: 1 / depth of every place."""
        P, cams = self.unpack(x)
        d, out = P.rays(self.p), np.empty((len(self.p), 2))
        for i, c in enumerate(cams):
            m = self.view == i
            q = (d[m] - near[self.at[m]][:, None] * c.at) @ c.R.T
            z = np.where(np.abs(q[:, 2:]) < 1e-9, 1e-9, q[:, 2:])
            u = q[:, :2] / z
            out[m] = u * (1 + c.bend * (u ** 2).sum(1, keepdims=True)) * c.focal - self.c[m]
        return out

    def begin(self, x):
        """Inverse depths from the rays alone; the views' distances brought to the first one's scale. (x, near) or None when they look behind."""
        P, cams = self.unpack(x)
        x, d = x.copy(), P.rays(self.p)
        near, have = np.zeros(self.n), np.zeros(self.n, bool)
        order, by = list(range(len(cams))), {}
        for i in order:
            m = self.view == i
            c = cams[i]
            ray = c.rays(self.c[m] + np.array(c.size) / 2)
            a, b = np.cross(ray, d[m]), np.cross(ray, np.broadcast_to(c.at, ray.shape))
            by[i] = (self.at[m], (a * b).sum(1) / np.maximum((b * b).sum(1), 1e-12))
        for i in order:
            at, r = by[i]
            if i:
                k = have[at] & (r > 0) & (near[at] > 0)
                if k.sum() < 20:
                    return None
                s = float(np.median(r[k] / near[at][k]))
                r = r / s
                x[self.head + 6 * i + 3:self.head + 6 * i + 6] *= s
            new = ~have[at]
            near[at[new]], have[at] = r[new], True
        if (near > 0).mean() < 0.8:
            return None
        return x, np.maximum(near, 0.02 * np.median(near[near > 0]))

    def run(self, x, near, steps=40, keep=None, extra=None):
        """Levenberg-Marquardt, the depths eliminated. keep: unknowns held still. extra(x, near) -> residuals of a wish (walls that are square)."""
        lam, free = 1e-3, np.ones(len(x), bool)
        if keep is not None:
            free[list(keep)] = False
        idx = np.nonzero(free)[0]

        def cost(e, w=None):
            c = 2 * SOFT ** 2 * (np.sqrt(1 + (e ** 2).sum(1) / SOFT ** 2) - 1).sum()
            return c if w is None else c + (w ** 2).sum()
        e = self.errors(x, near)
        g = extra(x, near) if extra else None
        now = cost(e, g)
        for _ in range(steps):
            w = 1 / np.sqrt(1 + (e ** 2).sum(1) / SOFT ** 2)
            J = np.empty((len(e), 2, len(idx)))
            G = np.empty((0 if g is None else len(g), len(idx)))
            for k, i in enumerate(idx):
                h = 1e-6
                y = x.copy()
                y[i] += h
                J[:, :, k] = (self.errors(y, near) - e) / h
                if g is not None:
                    G[:, k] = (extra(y, near) - g) / h
            hz = 1e-5 * float(np.median(near))
            Z = (self.errors(x, near + hz) - e) / hz
            A = np.einsum("nik,nil,n->kl", J, J, w)
            r = np.einsum("nik,ni,n->k", J, e, w)
            if g is not None:
                A, r = A + G.T @ G, r + G.T @ g
            zz = np.bincount(self.at, w * (Z ** 2).sum(1), self.n)
            zr = np.bincount(self.at, w * (Z * e).sum(1), self.n)
            B = np.zeros((self.n, len(idx)))
            np.add.at(B, self.at, np.einsum("nik,ni,n->nk", J, Z, w))
            better = False
            for _ in range(8):
                Zd = zz * (1 + lam) + 1e-12
                S = A + lam * np.diag(np.diag(A)) + 1e-12 * np.eye(len(A)) - (B / Zd[:, None]).T @ B
                try:
                    dx = np.linalg.solve(S, -(r - B.T @ (zr / Zd)))
                except np.linalg.LinAlgError:
                    lam *= 8
                    continue
                dz = -(zr + B @ dx) / Zd
                y = x.copy()
                y[idx] += np.clip(dx, -0.5, 0.5)
                n2 = np.maximum(near + dz, 0.05 * near)
                e2 = self.errors(y, n2)
                g2 = extra(y, n2) if extra else None
                c2 = cost(e2, g2)
                if np.isfinite(c2) and c2 < now:
                    gain = now - c2
                    x, near, e, g, now, better, lam = y, n2, e2, g2, c2, True, max(lam / 6, 1e-9)
                    break
                lam *= 6
            if not better or gain < 1e-6 * now:
                break
        return x, near, now


def _normal(F, Kc, Kp):
    E = Kc.T @ F @ Kp
    return E / max(np.linalg.norm(E), 1e-12)


def _K(f, cx, cy):
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])


def _starts(fit, most=8):
    """Lenses to begin with: those with which each view's epipolar geometry is that of a real camera (two equal singular values)."""
    import cv2
    Fs = []
    for at, p, c in fit.obs:
        F, _ = cv2.findFundamentalMat(p.astype(np.float64), c.astype(np.float64), cv2.USAC_MAGSAC, 1.0, 0.9999, 20000)
        if F is None or F.shape != (3, 3):
            raise TooLittle("The views do not fit one projector and one room. Was the projector or the webcam moved during a scan?")
        Fs.append(F)
    w, h = fit.psize
    got = []
    for a in FIRST_P:
        for b in FIRST_ROW:
            for c in FIRST_C:
                bad, poses = 0.0, []
                for F, (at, p, q), s in zip(Fs, fit.obs, fit.sizes):
                    Kp, Kc = _K(a * w, w / 2, b * h), _K(c * s[0], s[0] / 2, s[1] / 2)
                    E = _normal(F, Kc, Kp)
                    v = np.linalg.svd(E)[1]
                    bad += (v[0] - v[1]) / v[0]
                    poses.append((E, Kp, Kc, p, q))
                got.append((bad, a * w, b * h, c, poses))
    got.sort(key=lambda g: g[0])
    out = []
    for bad, fp, row, c, poses in got[:most]:
        P = []
        for E, Kp, Kc, p, q in poses:
            n = lambda K, u: (u - K[:2, 2]) / K[0, 0]
            _, R, t, _ = cv2.recoverPose(E, n(Kp, p), n(Kc, q), np.eye(3))
            P.append((R, -(R.T @ t).ravel()))
        x = fit.pack(fp, row, [(c * k[0], 0.0) for k in fit.kinds], P)
        b = fit.begin(x)
        if b is not None:
            out.append(b)
    return out


def _observations(views, cell):
    """(obs by view, their cell numbers, g). A place is a cell of the projector's picture; each view has its own mean place in it, so the photo's
    place is moved to the cell's common middle along the local slope: the views then speak of exactly the same ray."""
    g = gather(views, None, cell)
    rows, cols = g["there"][0].shape
    out, mid = [], np.stack(np.meshgrid((np.arange(cols) + 0.5) * cell, (np.arange(rows) + 0.5) * cell), -1)
    for at, by, there in zip(g["at"], g["by"], g["there"]):
        ok = there.copy()
        move = np.zeros_like(at)
        slope = []
        for ax in (0, 1):                                            # photo px per projector px, from the neighbours on both sides
            a, b = np.roll(at, 1, 1 - ax), np.roll(at, -1, 1 - ax)
            pa, pb = np.roll(by, 1, 1 - ax), np.roll(by, -1, 1 - ax)
            fine = np.roll(there, 1, 1 - ax) & np.roll(there, -1, 1 - ax) & there
            fine[(slice(None), [0, -1]) if ax == 0 else ([0, -1], slice(None))] = False
            d = (pb - pa)[..., ax]
            fine &= d > cell
            with np.errstate(divide="ignore", invalid="ignore"):
                k = np.where(fine[..., None], (b - a) / np.where(d == 0, 1, d)[..., None], 0)
                bent = np.linalg.norm(at - (a + (b - a) * (((by - pa)[..., ax]) / np.where(d == 0, 1, d))[..., None]), axis=-1)
            size = np.linalg.norm(b - a, axis=-1)
            ok &= fine & (bent < 0.06 * size + 0.4)                    # a step or an edge between the neighbours: not one surface
            slope.append(k)
        off = mid - by
        move = slope[0] * off[..., :1] + slope[1] * off[..., 1:]
        k = np.nonzero(ok.ravel())[0]
        out.append((k, mid.reshape(-1, 2)[k], (at + move).reshape(-1, 2)[k]))
    return out, g


def _one_flat(obs, sizes):
    """The share of the places that one flat surface explains, over all views. A lens that bends makes a flat wall look bulged: so with the bend that
    makes it flattest."""
    import cv2
    share = []
    for (_, p, c), size in zip(obs, sizes):
        k = np.random.default_rng(0).choice(len(p), min(len(p), 1200), replace=False)

        def flat(bend):
            H, m = cv2.findHomography(p[k], Lens(bend, size).undo(c[k]), cv2.RANSAC, 0.8, maxIters=400)
            return 0.0 if H is None else float(m.mean())
        wide = max(np.linspace(-0.24, 0.16, 11), key=flat)
        share.append(max(flat(b) for b in np.linspace(wide - 0.04, wide + 0.04, 17)))
    return min(share)


def _numbered(obs):
    """Places seen, numbered 0..n-1, those of one view only among them (they still say something about its lens)."""
    all_ = np.unique(np.concatenate([o[0] for o in obs]))
    return [(np.searchsorted(all_, k), p, c) for k, p, c in obs], all_


def solve(views, cell=CELL, doubt=True):
    """dict(projector, cameras, off: median miss in photo px by view, places, near, range: {name: (low, high)}, angle: degrees between the rays, words)."""
    if len(views) < 2:
        raise TooLittle("One scan shows no depth. Scan again from at least one other place, a metre or so away.")
    obs, g = _observations(views, cell)
    for i, (k, _, _) in enumerate(obs):
        if len(k) < FEW:
            raise TooLittle(f"Scan {i + 1} sees too little of the projector's picture to measure the room.")
    if min(len(np.intersect1d(obs[0][0], o[0])) for o in obs[1:]) < FEW:
        raise TooLittle("The scans hardly see the same part of the projector's picture. Let their views overlap more.")
    sizes = [(v["ok"].shape[1], v["ok"].shape[0]) for v in views]
    if _one_flat(obs, sizes) > FLAT:
        raise TooLittle("Everything seen lies on one flat wall. A second wall, the ceiling or some furniture in the picture is needed to measure the lenses.")
    obs, names = _numbered(obs)
    fit = _Fit(obs, sizes, views[0]["size"])
    held = [3 + 2 * k for k in range(len(fit.kinds))]                    # the bend only once the rest stands
    tries = [fit.run(x, n, 12, keep=held) for x, n in _starts(fit)]
    if not tries:
        raise TooLittle("No lens fits these scans. Was the projector or the furniture moved between them?")
    tries = sorted(tries, key=lambda t: t[2])[:3]
    x, near, c = min((fit.run(x, n, 60) for x, n, _ in tries), key=lambda t: t[2])
    x, near = _unit(fit, x, near)
    P, cams = fit.unpack(x)
    r = np.linalg.norm(fit.errors(x, near), axis=1)
    off = [float(np.median(r[fit.view == i])) for i in range(len(views))]
    X = P.rays(fit.p) / near[fit.at][:, None]
    a = [_between(X[fit.view == i], cams[i].at) for i in range(len(views))]
    out = dict(projector=P, cameras=cams, off=off, angle=a, cost=float(c), places=names, near=near, cell=cell, grid=g, fit=fit, x=x)
    if max(a) < ALIKE:
        raise TooLittle(f"The scans were made from nearly the same place (the rays meet at {max(a):.1f} degrees). Move the webcam further to the side.")
    out["apart"] = _apart(X, fit, cams)
    if out["apart"] < APART:
        raise TooLittle(f"The scans were all made from nearly the same place ({out['apart']:.0f} degrees apart). Two such scans agree with each other and with almost any "
                        "lens. Move the webcam a good step to the side, at least a fifth of its distance to the wall, and scan again.")
    if doubt:
        out["range"] = _doubt(fit, x, near)
    return out


def _unit(fit, x, near):
    k = float(np.linalg.norm(x[fit.head + 3:fit.head + 6]))
    x = x.copy()
    for i in range(len(fit.sizes)):
        x[fit.head + 6 * i + 3:fit.head + 6 * i + 6] /= k
    return x, near * k


def _between(X, at):
    a, b = X / np.linalg.norm(X, axis=1)[:, None], X - at
    b = b / np.linalg.norm(b, axis=1)[:, None]
    return float(np.degrees(np.median(np.arccos(np.clip((a * b).sum(1), -1, 1)))))


def _apart(X, fit, cams):
    """The largest angle between two webcams, seen from the middle of what they see."""
    m = np.median(X, axis=0)
    v = [(c.at - m) / np.linalg.norm(c.at - m) for c in cams]
    return max(float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))) for i, a in enumerate(v) for b in v[:i])


def _doubt(fit, x, near, parts=(3, 2)):
    """How far the lenses move when one part of the picture is left out, part by part: this also shows what the model cannot explain, which the
    spread of the errors alone hides. {name: (low, high)}, two and a half standard deviations to each side (six parts are few)."""
    w, h = fit.psize
    i = np.clip(fit.p[:, 0] / w * parts[0], 0, parts[0] - 1).astype(int) + parts[0] * np.clip(fit.p[:, 1] / h * parts[1], 0, parts[1] - 1).astype(int)
    got = []
    for k in np.unique(i):
        m = i != k
        used, at = np.unique(fit.at[m], return_inverse=True)
        o = [(at[fit.view[m] == v], fit.p[m & (fit.view == v)], fit.c[m & (fit.view == v)] + np.array(fit.sizes[v]) / 2) for v in range(len(fit.sizes))]
        if min(len(q[0]) for q in o) < FEW / 2:
            continue
        f = _Fit(o, fit.sizes, fit.psize)
        y, _, _ = f.run(x, near[used], 25)
        P, c = f.unpack(y)
        got.append((P.focal, P.centre[1], c[0].focal))
    P, c = fit.unpack(x)
    out, n = {}, len(got)
    for name, v, a in zip(("projector", "row", "webcam"), (P.focal, P.centre[1], c[0].focal), np.array(got).T if got else ((), (), ())):
        s = np.sqrt((n - 1) / n * ((np.asarray(a) - np.mean(a)) ** 2).sum()) if n > 2 else np.inf      # the jackknife
        out[name] = (float(v - 2.5 * s), float(v + 2.5 * s))
    return out


# ------------------------------------------------------------------ flat parts, and walls that are square

def _plane(X):
    """(normal towards the projector, a point on it, median distance of the points from it), a few strays ignored."""
    w = np.ones(len(X))
    for _ in range(20):
        c = (X * w[:, None]).sum(0) / w.sum()
        n = np.linalg.svd((X - c) * np.sqrt(w)[:, None], full_matrices=False)[2][2]
        e = (X - c) @ n
        w = 1 / (1 + (e / (1.5 * np.median(np.abs(e)) + 1e-9)) ** 2)
    return (n if n @ c < 0 else -n), c, float(np.median(np.abs(e)))


def _points(fit, x, near):
    """The room's points of the fit's places, one each, and their projector px."""
    P, _ = fit.unpack(x)
    first = np.unique(fit.at, return_index=True)[1]
    return P.rays(fit.p[first]) / near[:, None], fit.p[first]


def flats(r, least=60):
    """The flat parts that are big enough to say how they stand: [dict(places: which of the fit's, cells, normal, at, rough, share)], biggest first."""
    g = r["grid"]                                                 # the fit's own cells: fine enough for walls, and eight times quicker
    found = joined(planes(g), g)
    X, p = _points(r["fit"], r["x"], r["near"])
    i = np.clip(p / g["cell"], 0, None).astype(int)
    out = []
    for f in found:
        rows, cols = f["cells"].shape
        m = f["cells"][np.minimum(i[:, 1], rows - 1), np.minimum(i[:, 0], cols - 1)]
        if m.sum() >= least:
            n, c, e = _plane(X[m])
            out.append(dict(places=np.nonzero(m)[0], cells=f["cells"], normal=n, at=c, rough=e / np.linalg.norm(c), share=f["share"]))
    return out


def angle(a, b):
    """Degrees between two flat parts, 0 to 90."""
    return float(np.degrees(np.arccos(min(1.0, abs(float(a["normal"] @ b["normal"]))))))


def corner(parts, within=SQUARE):
    """Three flat parts (their numbers) that meet nearly at right angles, the biggest such; or None."""
    n = len(parts)
    for a in range(n):
        for b in range(a + 1, n):
            for c in range(b + 1, n):
                if all(angle(parts[i], parts[j]) > 90 - within for i, j in ((a, b), (b, c), (a, c))):
                    return a, b, c
    return None


def squared(r, parts=None, within=SQUARE):
    """The same fit under the wish that three walls which already meet nearly square are square; r itself, with r["square"] None, when there are none.

    The wish only moves what the scans leave open: the row the projector's lens looks at, and all that goes with it. r["square"] says
    dict(parts, angles: as measured, moved: focal px, cost: how much worse the scans are explained). The three parts then also have `square`: their
    normal at exact right angles to the others, for drawing them. The measured points stay where they were measured."""
    parts = flats(r) if parts is None else parts
    k = corner(parts, within)
    if k is None:
        return dict(r, square=None, parts=parts)
    fit, unit = r["fit"], max(r["cost"], 1e-9) / max(2 * len(r["fit"].at) - r["fit"].n - len(r["x"]), 1)

    def at(row, x, near):
        y = x.copy()
        y[1] = row
        y, near, c = fit.run(y, near, 30, keep=[1])
        X, _ = _points(fit, y, near)
        n = [_plane(X[parts[i]["places"]])[0] for i in k]
        off = [90 - np.degrees(np.arccos(min(1.0, abs(float(n[a] @ n[b]))))) for a, b in ((0, 1), (1, 2), (0, 2))]
        return (c / unit + sum((v / 0.3) ** 2 for v in off)), y, near, c, float(sum(off))
    lo, hi = (r.get("range", {}).get("row") or (r["projector"].centre[1] - 80, r["projector"].centre[1] + 80))
    h = fit.psize[1]
    step = float(np.clip((hi - lo) / 4 / h, 0.01, 0.06))
    best = at(r["x"][1], r["x"], r["near"])
    while step > 0.0015:
        side = [at(best[1][1] + s * step, best[1], best[2]) for s in (-1, 1)]
        good = min(side, key=lambda t: t[0])
        if good[0] < best[0]:
            best = good
        else:
            step /= 2.5
    x, near = _unit(fit, best[1], best[2])
    P, cams = fit.unpack(x)
    e = np.linalg.norm(fit.errors(x, near), axis=1)
    out = dict(r, projector=P, cameras=cams, x=x, near=near, cost=float(best[3]), off=[float(np.median(e[fit.view == i])) for i in range(len(cams))],
               square=dict(parts=k, angles=[angle(parts[i], parts[j]) for i, j in ((k[0], k[1]), (k[1], k[2]), (k[0], k[2]))], moved=P.focal - r["projector"].focal, cost=float(best[3] / max(r["cost"], 1e-9) - 1)))
    X, _ = _points(fit, x, near)
    again = []
    for p in parts:
        n, c, w = _plane(X[p["places"]])
        again.append(dict(p, normal=n, at=c, rough=w / np.linalg.norm(c)))
    N = np.stack([again[i]["normal"] for i in k])
    u, _, v = np.linalg.svd(N)                                         # the nearest three directions at right angles
    for i, n in zip(k, u @ v):
        again[i]["square"] = n
    return dict(out, parts=again)


# ------------------------------------------------------------------ every measured place

def cloud(r, views, most=None):
    """All that was measured as points: dict(X, color 0..255, px: the projector's, view, miss: photo px the two rays pass each other by)."""
    P, out = r["projector"], []
    for i, (c, v) in enumerate(zip(r["cameras"], views)):
        ys, xs = np.nonzero(v["ok"])
        p = np.stack([v["px"][ys, xs], v["py"][ys, xs]], 1).astype(float)
        d, ray = P.rays(p), c.rays(np.stack([xs + 0.5, ys + 0.5], 1))
        a, b = np.cross(ray, d), np.cross(ray, np.broadcast_to(c.at, ray.shape))
        near = (a * b).sum(1) / np.maximum((b * b).sum(1), 1e-12)
        good = near > 1e-3
        X = d / np.where(good, near, 1.0)[:, None]
        miss = np.linalg.norm(c.pixel(X) - np.stack([xs + 0.5, ys + 0.5], 1), axis=1)
        good &= (miss < max(1.0, 4 * r["off"][i])) & (((X - c.at) @ c.R.T)[:, 2] > 0)
        photo = v.get("photo")
        col = (photo if photo is not None and photo.ndim == 3 else np.repeat(v["white"][..., None], 3, 2))[ys, xs]
        out.append((X[good], np.clip(col[good], 0, 255).astype(np.uint8), p[good], np.full(good.sum(), i, np.uint8), miss[good]))
    X, col, p, view, miss = (np.concatenate(a) for a in zip(*out))
    if most and len(X) > most:
        k = np.random.default_rng(0).choice(len(X), most, replace=False)
        X, col, p, view, miss = X[k], col[k], p[k], view[k], miss[k]
    return dict(X=X.astype(np.float32), color=col, px=p.astype(np.float32), view=view, miss=miss.astype(np.float32))


def depth_doubt(r, X):
    """How far off a distance may be, as a share of it, for points X: one photo pixel's worth of the fit's usual miss, by the angle of the rays."""
    X = np.asarray(X, float)
    best = np.full(len(X), np.inf)
    for c, off in zip(r["cameras"], r["off"]):
        a, b = X, X - c.at
        la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        s = np.linalg.norm(np.cross(a, b), axis=1) / np.maximum(la * lb, 1e-12)
        best = np.minimum(best, off / c.focal * lb / np.maximum(s, 1e-6) / la)
    return best


def distance(r, a, b, views):
    """The distance between the room's places lit by two projector pixels, in the model's unit; None where nothing was measured near them."""
    got = []
    for q in (a, b):
        c = cloud_near(r, views, q)
        if c is None:
            return None
        got.append(c)
    return float(np.linalg.norm(got[0] - got[1]))


def cloud_near(r, views, q, reach=6.0):
    pts = []
    for v, c, off in zip(views, r["cameras"], r["off"]):
        ys, xs = np.nonzero(v["ok"] & (np.abs(v["px"] - q[0]) < reach) & (np.abs(v["py"] - q[1]) < reach))
        if len(xs) < 3:
            continue
        sub = dict(v, ok=np.zeros_like(v["ok"]))
        sub["ok"][ys, xs] = True
        k = cloud(dict(r, cameras=[c], off=[off]), [sub])
        if len(k["X"]):
            pts.append(np.median(k["X"], axis=0))
    return np.mean(pts, axis=0) if pts else None


def upright(r):
    """Rotation from the projector's axes to the room's (x right, y up, z out of the back wall towards the viewer): from the three square walls, or else
    from the flat part most like a ceiling or floor and the biggest wall. (matrix, sure)."""
    parts = r.get("parts") or []
    if not parts:
        return np.diag([1.0, -1.0, -1.0]), False
    way = lambda p: p.get("square", p["normal"])
    lying = max(parts, key=lambda p: (("square" in p), abs(p["normal"][1])))
    up = way(lying) * (-1 if way(lying)[1] > 0 else 1)
    level = abs(up[1]) > 0.7
    if not level:
        up = np.array([0.0, -1.0, 0.0])
    walls = [p for p in parts if abs(way(p) @ up) < 0.35]
    back = way(max(walls, key=lambda p: (("square" in p), p["share"] * abs(p["normal"][2])))) if walls else np.array([0.0, 0.0, -1.0])
    back = back - (back @ up) * up
    back /= np.linalg.norm(back)
    return np.stack([np.cross(up, back), up, back]), bool(level and walls)


def words(r, scale=None):
    """What a person should know about the measurement, honest first."""
    P, rng, sq = r["projector"], r.get("range", {}), r.get("square")
    say = [f"The projector's lens: {P.focal:.0f} px" + (f" (between {rng['projector'][0]:.0f} and {rng['projector'][1]:.0f})" if rng else "") + f", looking at row {P.centre[1]:.0f}.",
           f"The scans are explained to {max(r['off']):.2f} photo pixels (the typical miss of the worst one); the webcam's places are {r['apart']:.0f} degrees apart."]
    if sq:
        say.append("ASSUMED SQUARE: three walls measured at " + ", ".join(f"{a:.1f}" for a in sq["angles"]) + " degrees to each other are drawn at 90. The points stay as measured.")
    else:
        say.append("Measured only: nothing was assumed about the walls.")
    if rng and (rng["projector"][1] - rng["projector"][0]) > 0.15 * P.focal and not sq:
        say.append("That is a wide range: distances may be off by several percent. A scan from a third place, further to the side, would help.")
    say.append("Lengths are in metres, by the tape." if scale else "Lengths have no unit yet: measure one distance with a tape to get metres.")
    return say


# ------------------------------------------------------------------ the finished model, and its file

def measure(views, square=True, tape=(), say=lambda text: None):
    """The whole model from scans: solve, flat parts, square walls when the scans show them (square=False: never), points.

    tape: [((x, y), (x, y), metres)], distances between places lit by two projector pixels. The first one gives the unit, every other one is only
    compared and never used: that is the one figure here that does not come from the scans themselves."""
    say("measuring the lenses and the webcam's places")
    r = solve(views)
    say("looking for walls")
    r = dict(r, parts=flats(r))
    if square:
        r = squared(r, r["parts"])
    unit, checks = None, []
    for a, b, metres in tape:
        d = distance(r, a, b, views)
        if d is None or not metres > 0:
            checks.append(dict(metres=metres, model=None, off=None))
        elif unit is None:
            unit = metres / d
        else:
            checks.append(dict(metres=metres, model=d * unit, off=d * unit / metres - 1))
    say("placing every measured point")
    c = cloud(r, views)
    A, sure = upright(r)
    text = words(r, unit)
    for k in checks:
        text.append("A tape distance lies where nothing was measured: it was not used." if k["model"] is None else
                    f"Compared with the tape: {k['model']:.3f} m in the model, {k['metres']:.3f} m measured ({100 * k['off']:+.1f}%).")
    if not sure:
        text.append("No ceiling or floor was found: up is taken from the projector, which may be tilted.")
    return dict(r, cloud=c, axes=A, level=sure, unit=unit, checks=checks, words=text)


def save(m, folder):
    """room.json (lenses, places, flat parts, quality) and points.npz. They show the room: private, like the scans."""
    import hashlib
    import json
    c, P = m["cloud"], m["projector"]
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "points.npz", X=c["X"], color=c["color"], px=np.round(c["px"] * 16).astype(np.uint16), view=c["view"])
    flat = lambda a: np.round(np.asarray(a, float), 6).tolist()
    d = dict(version=1, projector=dict(focal=P.focal, centre=flat(P.centre), size=list(P.size)),
             cameras=[dict(focal=k.focal, bend=k.bend, R=flat(k.R), at=flat(k.at), size=list(k.size)) for k in m["cameras"]],
             parts=[dict(normal=flat(p["normal"]), at=flat(p["at"]), rough=float(p["rough"]), share=float(p["share"]), **({"square": flat(p["square"])} if "square" in p else {}))
                    for p in m["parts"]],
             square=None if not m.get("square") else dict(m["square"], parts=list(m["square"]["parts"])), range=m.get("range"), off=m["off"], apart=m["apart"],
             axes=flat(m["axes"]), level=m["level"], unit=m["unit"], checks=m["checks"], words=m["words"])
    d["id"] = hashlib.sha256(json.dumps([d["projector"], d["cameras"]], sort_keys=True).encode()).hexdigest()[:12]
    (folder / "room.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    return d


def load(folder):
    """What `save` wrote, as `measure` gives it (without the fit itself)."""
    import json
    d = json.loads((folder / "room.json").read_text(encoding="utf-8"))
    if d.get("version") != 1:
        raise ValueError("this room model was made by another version: measure it again from the scans")
    with np.load(folder / "points.npz", allow_pickle=False) as z:
        c = dict(X=z["X"], color=z["color"], px=z["px"].astype(np.float32) / 16, view=z["view"])
    P = d["projector"]
    return dict(d, projector=Projector(P["focal"], tuple(P["centre"]), tuple(P["size"])), cloud=c, axes=np.array(d["axes"]),
                cameras=[Camera(k["focal"], k["bend"], np.array(k["R"]), np.array(k["at"]), tuple(k["size"])) for k in d["cameras"]],
                parts=[{k: np.array(v) if isinstance(v, list) else v for k, v in p.items()} for p in d["parts"]])
