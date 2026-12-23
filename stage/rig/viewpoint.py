"""Where somebody sits, from an ordinary photo of the running show.

The photo shows the same picture that Stage sends. Spots of the picture are found again in the photo; the room model says where in the room each of them
lies; and only one place of the camera explains them all. Nothing is asked of the photo but that it was taken from the viewer's place while Stage showed the picture
it is compared with (hold it still: FREEZE). Its lens is found with it; what a phone writes into the file is not looked at.

    find(photo, shown, geometry)    dict(at: the place in the room model's axes and units, focal, off: photo px, places, walls, spread, words)

`NoPlace` says why not, and what would help. Deep pictures (a hall behind the wall) are right from this one place only. Relief near the wall holds from everywhere."""
import math

import numpy as np

from ..mapping import blocks as B

WIDE = 1400                    # photos are looked at this wide
FEW = 24                       # spots that must agree
NEAR = 4.0                     # photo px (at WIDE) a spot may be off to count as agreeing
FOCALS = (0.55, 1.9)           # of the photo's longer side: from a very wide phone lens to a slight tele
UNSURE = 0.12                  # distances to the back wall: a place known no better than this is not given


class NoPlace(ValueError):
    """The photo does not tell; the text says why and what would help."""


def _grey(im, wide):
    import cv2
    k = wide / max(im.shape[:2])
    im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    g = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    g = (255 * (g.astype(np.float32) / 255) ** 0.55).astype(np.uint8)              # a dark room: what is dim counts too
    return cv2.createCLAHE(3.0, (12, 8)).apply(g), k


def _matches(photo, shown):
    """(photo px, projector px of the shown picture) of spots that look alike, both ways."""
    import cv2
    a, ka = _grey(photo, WIDE)
    b, kb = _grey(shown, 1600)
    s = cv2.SIFT_create(9000, contrastThreshold=0.012)
    pa, da = s.detectAndCompute(a, None)
    pb, db = s.detectAndCompute(b, None)
    if da is None or db is None or len(pa) < FEW or len(pb) < FEW:
        return np.zeros((0, 2)), np.zeros((0, 2)), ka
    da, db = (np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-9)) for d in (da, db))
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da.astype(np.float32), db.astype(np.float32), k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.82 * x[1].distance]
    return np.array([pa[g.queryIdx].pt for g in good]).reshape(-1, 2), np.array([pb[g.trainIdx].pt for g in good]).reshape(-1, 2) / kb, ka


def _pose(X, u, size, tries=1500, seed=1):
    """(focal, rotation, place, agreeing) with the most agreeing spots, over a range of lenses."""
    import cv2
    w, h = size
    best = None
    cv2.setRNGSeed(seed)
    for f in np.geomspace(FOCALS[0] * w, FOCALS[1] * w, 15):
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        try:
            ok, r, t, inl = cv2.solvePnPRansac(X, u, K, None, iterationsCount=tries, reprojectionError=2.2 * NEAR, confidence=0.999, flags=cv2.SOLVEPNP_AP3P)
        except cv2.error:                                             # a sample no camera can explain
            continue
        if not ok or inl is None or len(inl) < 8:
            continue
        x = _refine(np.concatenate([[math.log(f)], r.ravel(), t.ravel(), [0.0]]), X, u, size)
        e = _off(x, X, u, size)
        n = int((e < NEAR).sum())
        score = n - 0.02 * float(np.median(e[e < NEAR]) if n else 99) * n
        if best is None or score > best[0]:
            best = (score, x)
    return None if best is None else best[1]


def _project(x, X, size):
    import cv2
    R = cv2.Rodrigues(x[1:4])[0]
    q = X @ R.T + x[4:7]
    z = np.where(np.abs(q[:, 2]) < 1e-6, 1e-6, q[:, 2])
    u = q[:, :2] / z[:, None]
    u = u * (1 + x[7] * (u ** 2).sum(1, keepdims=True)) * math.exp(x[0]) + np.array(size) / 2
    return np.where(q[:, 2:] > 0, u, 1e6)


def _off(x, X, u, size):
    return np.linalg.norm(_project(x, X, size) - u, axis=1)


def _refine(x, X, u, size, rounds=30, bend=False):
    """Least squares with errors beyond NEAR counting less and less."""
    n = 8 if bend else 7
    lam = 1e-3

    def cost(e):
        return (NEAR ** 2 * np.log1p((e / NEAR) ** 2)).sum()
    r = _project(x, X, size) - u
    now = cost(np.linalg.norm(r, axis=1))
    for _ in range(rounds):
        w = 1 / (1 + (r ** 2).sum(1) / NEAR ** 2)
        J = np.stack([(_project(x + np.eye(8)[k] * 1e-5, X, size) - u - r) / 1e-5 for k in range(n)], -1)
        A, g = np.einsum("nik,nil,n->kl", J, J, w), np.einsum("nik,ni,n->k", J, r, w)
        A += np.diag([25.0 * 0.15 * (k == 0) for k in range(n)])                       # a slight liking for the lens it has: a far tele and a near wide look alike
        for _ in range(8):
            y = x.copy()
            y[:n] -= np.linalg.solve(A + lam * np.diag(np.diag(A)) + 1e-12 * np.eye(n), g)
            if not (math.log(0.4 * size[0]) < y[0] < math.log(2.6 * size[0])):
                lam *= 6
                continue
            r2 = _project(y, X, size) - u
            c = cost(np.linalg.norm(r2, axis=1))
            if c < now:
                done = now - c < 1e-7 * now
                x, r, now, lam = y, r2, c, max(lam / 6, 1e-9)
                break
            lam *= 6
        else:
            break
        if done:
            break
    return x


def _more(x, photo, shown, g, size, step=34):
    """Spots on an even raster, looked for near where the found place expects them: many more, and evenly spread. (points, photo px, wall)."""
    import cv2
    a, _ = _grey(photo, WIDE)
    b, kb = _grey(shown, g.size[0])
    W, H = g.size
    px = np.stack(np.meshgrid(np.arange(step, W - step, step), np.arange(step, H - step, step)), -1).reshape(-1, 2).astype(float)
    X, who = B.on_walls(g, px)
    ok = who >= 0
    px, X, who = px[ok], X[ok], who[ok]
    # the shown picture as the photo should see it, wall by wall
    out = np.zeros(a.shape, np.float32)
    seen = np.zeros(a.shape, bool)
    for i in range(len(g.walls)):
        m = who == i
        if m.sum() < 8:
            continue
        Hm, _ = cv2.findHomography(px[m], _project(x, X[m], size), 0)
        if Hm is None:
            continue
        mask = np.zeros(b.shape, np.uint8)
        yy, xx = np.mgrid[0:H:8, 0:W:8]
        mask[::8, ::8] = (B.on_walls(g, np.stack([xx, yy], -1).reshape(-1, 2).astype(float))[1] == i).reshape(xx.shape)
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
        t = cv2.warpPerspective(b.astype(np.float32), Hm, (a.shape[1], a.shape[0]))
        k = cv2.warpPerspective(mask, Hm, (a.shape[1], a.shape[0]), flags=cv2.INTER_NEAREST) > 0
        out[k & ~seen] = t[k & ~seen]
        seen |= k
    u = _project(x, X, size)
    P, U, who2 = [], [], []
    r, s = 16, 9
    for p, w, k in zip(X, u, who):
        cx, cy = int(round(w[0])), int(round(w[1]))
        if not (r + s < cx < a.shape[1] - r - s and r + s < cy < a.shape[0] - r - s) or not seen[cy - r:cy + r, cx - r:cx + r].all():
            continue
        t = out[cy - r:cy + r + 1, cx - r:cx + r + 1]
        if t.std() < 9:
            continue
        c = cv2.matchTemplate(a[cy - r - s:cy + r + s + 1, cx - r - s:cx + r + s + 1].astype(np.float32), t, cv2.TM_CCOEFF_NORMED)
        _, top, _, (mx, my) = cv2.minMaxLoc(c)
        if top < 0.55 or not (0 < mx < 2 * s and 0 < my < 2 * s):
            continue
        dx = (c[my, mx + 1] - c[my, mx - 1]) / max(2 * (2 * top - c[my, mx + 1] - c[my, mx - 1]), 1e-6)
        dy = (c[my + 1, mx] - c[my - 1, mx]) / max(2 * (2 * top - c[my + 1, mx] - c[my - 1, mx]), 1e-6)
        P.append(p)
        U.append((w[0] - 0 + (mx - s) + dx + (cx - w[0]), w[1] + (my - s) + dy + (cy - w[1])))
        who2.append(k)
    return np.array(P).reshape(-1, 3), np.array(U).reshape(-1, 2), np.array(who2, int)


def _place(x):
    import cv2
    return -(cv2.Rodrigues(x[1:4])[0].T @ x[4:7])


def find(photo, shown, g):
    """photo: RGB, any size. shown: what Stage sent to the projector, RGB, the whole output. g: blocks.Geometry of the measured room."""
    if not g.measured:
        raise NoPlace("A measured room is needed: make a room model first (entheoloom rig room).")
    u, px, k = _matches(photo, shown)
    if len(u) < FEW:
        raise NoPlace("The picture could not be found in the photo. Freeze a picture full of different shapes, darken the room, and photograph the whole projection.")
    px = px * g.size[0] / shown.shape[1]
    X, who = B.on_walls(g, px)
    X, u, who = X[who >= 0], u[who >= 0], who[who >= 0]
    size = (int(round(photo.shape[1] * k)), int(round(photo.shape[0] * k)))
    x = _pose(X, u, size)
    if x is None or (_off(x, X, u, size) < NEAR).sum() < FEW:
        n = 0 if x is None else int((_off(x, X, u, size) < NEAR).sum())
        raise NoPlace(f"Only {n} spots of the picture agree. Pictures that repeat (rows of blocks, many eyes) are hard to tell apart: freeze another one, or show the still pattern.")
    for _ in range(3):                                                 # now that the place is nearly known: the whole picture, evenly
        P, U, W = _more(x, photo, shown, g, size)
        if len(P) < FEW:
            break
        x = _refine(x, P, U, size, 40, bend=True)
        X, u, who = P, U, W
    e = _off(x, X, u, size)
    good = e < NEAR
    if good.sum() < FEW or good.mean() < 0.4:
        raise NoPlace(f"Only {int(good.sum())} of {len(e)} spots agree. Was the picture still the one that is compared, and has the projector not been moved since the room was measured?")
    X, u, who, e = X[good], u[good], who[good], e[good]
    x = _refine(x, X, u, size, 40, bend=True)
    at = _place(x)
    # how far the place moves when a part of the spots is left out
    part = (u[:, 0] > np.median(u[:, 0])).astype(int) + 2 * (u[:, 1] > np.median(u[:, 1])).astype(int)
    moved = [np.linalg.norm(_place(_refine(x, X[part != i], u[part != i], size, 25, bend=True)) - at) for i in range(4) if (part == i).any() and (part != i).sum() >= 12]
    spread = float(max(moved)) if moved else 9.0
    walls = len(np.unique(who[np.isin(who, [i for i in np.unique(who) if (who == i).sum() >= 6])]))
    if spread > UNSURE:
        raise NoPlace(f"The place is not certain (it moves by {spread:.0%} of the distance to the wall). " + ("Everything found lies on one wall: photograph the corner too." if walls < 2 else "Photograph more of the projection."))
    a = g.axes
    r, up, on = float(a[0] @ at), float(a[1] @ at), float(-(a[2] @ at))
    off = float(np.median(e)) / k
    side = lambda v, one, two: f"{abs(v):.2f} {one if v > 0 else two}"
    return dict(at=at, xyz=(r, up, on), focal=math.exp(x[0]) / k, off=off, places=int(len(X)), walls=walls, spread=spread, words=[
        f"The photo was taken {side(r, 'to the right of', 'to the left of')}, {side(up, 'above', 'below')} and {side(on, 'in front of', 'behind')} the projector's lens, in distances to the back wall.",
        f"{len(X)} spots on {walls} wall(s) agree, to {off:.1f} photo pixels. Left out in parts, the place moves by at most {spread:.1%} of that distance.",
        "What is drawn deep behind the wall will be right from this place only. Relief near the wall holds from everywhere."])
