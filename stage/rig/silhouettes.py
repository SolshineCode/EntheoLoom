"""The outlines of things that stand before a wall, from the light that does not arrive there.

A projector pixel that lights a leaf does not light the wall behind it: seen from the projector, the leaf's shadow is hidden exactly behind
the leaf. So nobody has to read the leaf itself, which is dark, glossy and thin. For every projector pixel and every wall the plane tells
where in each photo that light would land; if some camera sees it land there, the pixel is free, and what is left over is the silhouette, with
the holes in a leaf and most stems.

    seen, which = looks(views, walls, grid)   per view: 0..1 how surely each projector pixel reaches a wall; and which wall it is
    other, moves = aligned(newest, other)     an older view with every thing moved to where the newest scan has it
    blocked, strength = voted([newest, ...])  what is dark in every view
    things, unseen = proven(blocked, proof)   without what is only hidden from every camera
    things = objects(blocked, small, ...)     [dict(mask, name, area)], biggest first
    rings(mask)                               its outline as smooth closed curves in projector px, holes included
    surfaces, more = scene(views)             all of it from scans to Stage's surfaces: the walls below, the things on top

Dark is not enough, though: a leaf can also stand between the camera and a lit piece of wall. So each view says one of three things of a
projector pixel: the wall is seen lit, seen in shadow, or not seen. Only a shadow, or light that landed on something off the wall, proves a
thing. What is hidden from every camera is unknown: it is treated as wall and reported, so that somebody can look from another place."""
import numpy as np

AGREE, LOOSE = 3.0, 7.0        # projector px the decoded place may be from the wall: near its own cells, and where it is carried on further
WALL = 0.05                    # share of the projector's picture from which a flat part counts as a wall
LEAST = 500                    # projector px: smaller specks are dropped
FRAME, ALONG = 48, 240         # projector px: this near the picture's frame, an edge is followed this far by its light


def walls_of(things, g=None, share=WALL):
    """(walls, the smaller flat things) of what planes.joined gives. A smaller piece that lies in a wall's plane and is as bright (a strip of
    it beside the furniture) belongs to that wall."""
    from .planes import SHADE, _residual
    walls = [dict(t) for t in things if t["share"] >= share] or [dict(t) for t in things[:1]]
    small = []
    for t in things:
        if t["share"] >= share or (len(walls) == 1 and t is things[0]):
            continue
        home = None
        for w in walls if g is not None else ():
            r = _residual(w["H"], g)[t["cells"]]
            if np.median(r) < 5.0 and abs(np.median(g["shade"][w["cells"]]) - np.median(g["shade"][t["cells"]])) < SHADE:
                home = w if home is None or np.median(r) < np.median(_residual(home["H"], g)[t["cells"]]) else home
        if home is None:
            small.append(t)
        else:
            home["cells"] = home["cells"] | t["cells"]
    return walls, small


def _bulge(view_at, by, there, wall, H, size, cell):
    """How far, in photo px, the wall really lies from its flat model at every projector pixel: folds of a cloth, an uneven wall, a bent lens.
    Learnt from the wall's own cells and carried on smoothly behind what stands before it."""
    import cv2
    m = wall["cells"] & there
    q = np.concatenate([by, np.ones(by.shape[:2] + (1,))], -1) @ H.T
    with np.errstate(all="ignore"):
        d = view_at - q[..., :2] / q[..., 2:]
    m &= np.isfinite(d).all(-1) & (np.abs(np.nan_to_num(d, nan=99.0)).max(-1) < 6.0)
    d = np.where(m[..., None], d, 0.0).astype(np.float32)
    out, left = np.zeros_like(d), np.ones(m.shape, np.float32)
    for s in (1.5, 4.0, 12.0):                                          # the nearest cells where there are any, else those further off
        n = cv2.GaussianBlur(m.astype(np.float32), (0, 0), s)
        sure = np.clip(n / 0.25, 0, 1) * left
        out += (cv2.GaussianBlur(d, (0, 0), s) / np.maximum(n, 1e-4)[..., None]) * sure[..., None]
        left = left - sure
    w, h = size
    big = cv2.warpAffine(out, np.float32([[cell, 0, (cell - 1) / 2], [0, cell, (cell - 1) / 2]]), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return big[..., 0], big[..., 1]


def _upsampled(cells, cell, size):
    import cv2
    w, h = size
    m = cv2.resize(cells.astype(np.uint8), None, fx=cell, fy=cell, interpolation=cv2.INTER_NEAREST)[:h, :w]
    return cv2.copyMakeBorder(m, 0, h - m.shape[0], 0, w - m.shape[1], cv2.BORDER_REPLICATE)


def _in_shadow(photo, shone, on, unlit):
    """Where a view sees the wall itself in shadow, as against something else that stands before it. The shadowed wall keeps the wall's own
    colour and is darker by nearly the same factor everywhere round about (what the room throws back); a leaf, a pot, a book is not."""
    import cv2
    light = np.maximum(photo, 0.5).astype(np.float32) ** 2.2 if photo is not None else np.repeat(np.maximum(shone, 1.0)[..., None], 3, 2).astype(np.float32)
    k = (161, 161)
    n = cv2.blur(on.astype(np.float32), k)
    wide = cv2.blur(on.astype(np.float32), (601, 601))
    wall = np.where((n > 0.05)[..., None], cv2.blur(light * on[..., None], k) / np.maximum(n, 0.05)[..., None],
                    cv2.blur(light * on[..., None], (601, 601)) / np.maximum(wide, 1e-3)[..., None])
    rel = np.log(np.maximum(light, 1e-3) / np.maximum(wall, 1e-3))
    dim = rel.mean(-1)
    tint = np.abs(rel - dim[..., None]).max(-1)
    own = unlit & (tint < 0.45) & (dim < np.log(0.6))
    if own.sum() < 50:
        return np.zeros_like(unlit)
    # the usual depth of a shadow round about: the middle of what may be one, first over all, then near by
    usual = np.full(dim.shape, float(np.median(dim[own])), np.float32)
    for _ in range(2):
        like = (own & (np.abs(dim - usual) < 0.7)).astype(np.float32)
        m = cv2.blur(like, (401, 401))
        usual = np.where(m > 0.002, cv2.blur(dim * like, (401, 401)) / np.maximum(m, 1e-4), usual)
    return own & (np.abs(dim - usual) < 0.7)


def _on_line(view, at, by, there, tol=1.5):
    """Photo pixels whose answer lies on their line on the projector, as everything the projector lights does (see scan.regained). It needs no
    neighbours, so a stem three pixels wide passes."""
    import cv2

    from .views import _sampson
    shape = view["ok"].shape
    F = cv2.findFundamentalMat(at[there], by[there], cv2.USAC_MAGSAC, 1.0, 0.9999, 20000)[0] if there.sum() > 200 else None
    if F is None or F.shape != (3, 3):
        return view["ok"]
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    p = np.stack([view["px"].ravel(), view["py"].ravel()], 1).astype(float)
    return (_sampson(F, np.stack([x.ravel() + 0.5, y.ravel() + 0.5], 1).astype(float), p) < tol).reshape(shape)


def looks(views, walls, g):
    """What each view says by itself: [dict(free 0..1, light: [per wall] linear brightness there, shadow: the wall is seen without direct
    light, body: light landed there on something off the wall, nearer: the way things nearer than the walls are displaced in the photo, or None)], and which wall each pixel is nearest to."""
    import cv2
    size, cell = g["size"], g["cell"]
    w, h = size
    x, y = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
    away = [np.minimum(cv2.distanceTransform(1 - _upsampled(wall["cells"], cell, size), cv2.DIST_L2, 5), 100.0) for wall in walls]
    others = [np.min([a for k, a in enumerate(away) if k != n] or [np.full((h, w), 1e9, np.float32)], axis=0) for n in range(len(walls))]
    which, fits = np.full((h, w), -1, np.int8), np.full((h, w), 1e9, np.float32)
    out = []
    home = np.argmin(np.stack(away), 0)
    for k, v in enumerate(views):
        gap = np.clip(v["white"] - v["black"], 0, 255).astype(np.float32)
        span = gap ** 2.2
        best, light = np.zeros((h, w), np.float32), []
        shadow, body = np.zeros((h, w), bool), np.zeros((h, w), np.float32)
        sure = (gap >= 14.0) & (v["sigma"] < 2.0)                         # the stripes were read there: lit by the projector itself
        photo, nearer = v.get("photo"), []
        line = _on_line(v, g["at"][k], g["by"][k], g["there"][k])
        for n, wall in enumerate(walls):
            H = wall["H"][k]
            if H is None:
                light.append(None)
                continue
            dx, dy = _bulge(g["at"][k], g["by"][k], g["there"][k], wall, H, size, cell)
            with np.errstate(all="ignore"):
                d = H[2, 0] * x + H[2, 1] * y + H[2, 2]
                mx = ((H[0, 0] * x + H[0, 1] * y + H[0, 2]) / d).astype(np.float32) - 0.5 + dx
                my = ((H[1, 0] * x + H[1, 1] * y + H[1, 2]) / d).astype(np.float32) - 0.5 + dy
            there = lambda a, how=cv2.INTER_LINEAR: cv2.remap(a.astype(np.float32), mx, my, how, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            off = np.hypot(there(v["px"], cv2.INTER_NEAREST) - x, there(v["py"], cv2.INTER_NEAREST) - y)
            shone = there(span)
            # each wall speaks only where it is the nearest: the plane of a cloth passes so close before its wall that it would see the light
            # beside a thin stem and call the stem free
            mine_ = away[n] <= others[n] + 24.0
            on = cv2.morphologyEx(((off < np.where(away[n] < 12, AGREE, LOOSE)) & mine_ & (shone > 200)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            # how bright beside its surroundings on the same wall: the edge of a thing is where that falls to half
            # (only its own cells count: just past a cloth's edge the brighter wall behind it may lie in the same plane)
            mine = on * (away[n] < 1.0)
            usual, wide = shone, 81
            n_ = cv2.blur(mine.astype(np.float32), (wide, wide))
            far_ = cv2.blur(mine.astype(np.float32), (5 * wide, 5 * wide))
            usual = np.where(n_ > 0.05, cv2.blur(shone * mine, (wide, wide)) / np.maximum(n_, 0.05), cv2.blur(shone * mine, (5 * wide, 5 * wide)) / np.maximum(far_, 1e-3))
            rel = np.clip(shone / np.maximum(usual, 1.0), 0, 1.0) * cv2.dilate(on, np.ones((9, 9), np.uint8))     # the last pixels of an edge by brightness: there places blur
            best = np.maximum(best, rel)
            light.append(shone)
            inside = (mx > 0) & (my > 0) & (mx < span.shape[1] - 1) & (my < span.shape[0] - 1)
            colour = None if photo is None else cv2.remap(np.asarray(photo, np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            unlit = inside & (home == n) & (rel < 0.5) & (there(sure, cv2.INTER_NEAREST) < 0.5)
            shadow |= _in_shadow(colour, shone, on * (away[n] < 40.0), unlit)
            # photo pixels whose light belongs to this wall's part of the picture but did not land on the wall
            ys, xs = np.nonzero(sure & line)
            X, Y = v["px"][ys, xs], v["py"][ys, xs]
            i, j = np.clip(X, 0, w - 1).astype(int), np.clip(Y, 0, h - 1).astype(int)
            mine = home[j, i] == n
            astray = np.hypot(mx[j, i] + 0.5 - xs - 0.5, my[j, i] + 0.5 - ys - 0.5) > 7.0
            np.add.at(body, (j[mine & astray], i[mine & astray]), 1.0)
            off_ = np.stack([xs + 0.5 - mx[j, i] - 0.5, ys + 0.5 - my[j, i] - 0.5], 1)[mine & astray]
            if len(off_) > 200:
                nearer.append((len(off_), np.median(off_, 0)))
            # a cloth hung before a wall lies within a few pixels of it: a place belongs to the wall whose cells (told apart by their
            # brightness too) are nearest, and only between equals to the plane it fits better
            near = away[n] + 0.5 * off
            take = (rel > 0.5) & (near < fits)
            which[take], fits[take] = n, near[take]
        body = cv2.GaussianBlur(body, (0, 0), 3.0) > 0.03                # several of them close together
        out.append(dict(free=best, light=light, shadow=shadow, body=body, nearer=max(nearer, key=lambda q: q[0])[1] if nearer else None))
    return out, which


SEARCH, NEARBY = 14, 4         # projector px a thing may have moved between two scans; and a part of it beside the whole


PROOF = 0.6                    # share of a stretch that must be proven: on real scans true stems and leaves had 0.89 or more, ghosts 0.40 or less


def proven(blocked, evidence, by=8.0, least=60):
    """(things, unseen): what of the dark places is really blocked, and what is only hidden from every camera. Decided by stretches, not by
    single pixels: a ghost of a leaf picks up a stray proof here and there, and a real stem misses some."""
    import cv2
    part = cv2.GaussianBlur((evidence & blocked).astype(np.float32), (0, 0), by) / np.maximum(cv2.GaussianBlur(blocked.astype(np.float32), (0, 0), by), 1e-4)
    out = []
    for m in (blocked & (part > PROOF), blocked & (part <= PROOF)):
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        out.append(np.isin(lab, [c for c in range(1, n) if stats[c, cv2.CC_STAT_AREA] >= least]))
    # the tip of a leaf or the side of a glass, with little proof of its own, is part of the thing it is joined to over much of its edge; a
    # ghost hangs on by a thin end, or by none
    disc = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    wide = cv2.morphologyEx(cv2.copyMakeBorder(out[1].astype(np.uint8), 8, 8, 8, 8, cv2.BORDER_REPLICATE), cv2.MORPH_OPEN, disc(11))[8:-8, 8:-8]      # cut at thin necks
    n, lab, stats, _ = cv2.connectedComponentsWithStats(wide, connectivity=8)
    for c in range(1, n):
        x, y, w, h, a = stats[c]
        s = (slice(max(y - 9, 0), y + h + 9), slice(max(x - 9, 0), x + w + 9))
        m = (cv2.dilate((lab[s] == c).astype(np.uint8), disc(13)) > 0) & out[1][s]
        around = (cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~m
        if a < 6000 and (around & out[0][s]).sum() > 0.2 * max(around.sum(), 1):
            out[0][s] |= m
            out[1][s] &= ~m
    # crumbs go with what they touch
    crumbs = blocked & ~out[0] & ~out[1]
    near = cv2.dilate(out[0].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return out[0] | (crumbs & near), out[1] | (crumbs & ~near)


def _edges(blocked):
    import cv2
    e = cv2.morphologyEx(blocked.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    e[:6], e[-6:], e[:, :6], e[:, -6:] = False, False, False, False
    return e


def _shift(points, far, about, reach):
    """((dx, dy), share of the points that then lie on an edge) of the best shift. `far`: distance to the other's edges."""
    h, w = far.shape
    d = np.arange(-reach, reach + 1)
    best = (1e9, 0, 0)
    for sy in d + int(round(about[1])):
        yy = np.clip(points[:, 1] + sy, 0, h - 1)
        for sx in d + int(round(about[0])):
            c = np.minimum(far[yy, np.clip(points[:, 0] + sx, 0, w - 1)], 4.0).mean() + 0.01 * np.hypot(sx - about[0], sy - about[1])
            if c < best[0]:
                best = (c, sx, sy)
    _, sx, sy = best
    hit = far[np.clip(points[:, 1] + sy, 0, h - 1), np.clip(points[:, 0] + sx, 0, w - 1)] <= 1.5
    return (float(sx), float(sy)), float(hit.mean())


def aligned(newest, other, also=None):
    """(other moved so that each thing lies where the newest scan has it, [dict(at, moved, before, after)] per thing[, `also`, a mask, moved with it]). Plants grow, sag and get
    brushed against: every thing, and every part of a larger one, is looked for by its outline within SEARCH px."""
    import cv2
    a, b = newest < 0.5, other < 0.5
    both = a & (cv2.dilate(b.astype(np.uint8), np.ones((2 * SEARCH + 1,) * 2, np.uint8)) > 0)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(both.astype(np.uint8), connectivity=8)
    far = cv2.distanceTransform(1 - _edges(b).astype(np.uint8), cv2.DIST_L2, 5)
    edge = _edges(a)
    rng = np.random.default_rng(0)
    spots, told = [], []
    for c in range(1, n):
        x0, y0, w, h, area = stats[c]
        if area < 200:
            continue
        box = (slice(max(y0 - 2, 0), y0 + h + 2), slice(max(x0 - 2, 0), x0 + w + 2))
        ys, xs = np.nonzero(edge[box] & (cv2.dilate((lab[box] == c).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))
        p = np.stack([xs + box[1].start, ys + box[0].start], 1)
        if len(p) < 40:
            continue
        some = p[rng.choice(len(p), min(len(p), 1500), replace=False)]
        before = float((far[some[:, 1], some[:, 0]] <= 1.5).mean())
        s, after = _shift(some, far, (0, 0), SEARCH)
        if after < 0.3 or after < before + 0.05:                          # nothing convincing: left where it is
            s, after = (0.0, 0.0), before
        told.append(dict(at=[float(p[:, 0].mean()), float(p[:, 1].mean())], moved=[-s[0], -s[1]], before=before, after=after, edge=len(p)))
        for ty in range(y0 // 96, (y0 + h) // 96 + 1):
            for tx in range(x0 // 96, (x0 + w) // 96 + 1):
                q = p[(np.abs(p[:, 0] - (tx + 0.5) * 96) < 80) & (np.abs(p[:, 1] - (ty + 0.5) * 96) < 80)]
                if len(q) < 60:
                    continue
                here = q[rng.choice(len(q), min(len(q), 500), replace=False)]
                kept = float((far[np.clip(here[:, 1] + int(s[1]), 0, far.shape[0] - 1), np.clip(here[:, 0] + int(s[0]), 0, far.shape[1] - 1)] <= 1.5).mean())
                part, good = _shift(here, far, s, NEARBY)
                spots.append((*q.mean(0), *(part if good > kept + 0.08 and good > 0.4 else s)))
    h, w = newest.shape
    if not spots:
        return (other, told) if also is None else (other, told, also)
    # between the places where the shift is known it changes smoothly
    spots = np.array(spots)
    gx, gy = np.meshgrid(np.arange(0, w + 16, 16), np.arange(0, h + 16, 16))
    d2 = (gx[..., None] - spots[:, 0]) ** 2 + (gy[..., None] - spots[:, 1]) ** 2
    near = np.exp(-(d2 - d2.min(-1, keepdims=True)) / (2 * 40.0 ** 2))
    f = (near[..., None] * spots[:, 2:]).sum(-2) / near.sum(-1)[..., None]
    f = cv2.warpAffine(f.astype(np.float32), np.float32([[16, 0, 0], [0, 16, 0]]), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = x + f[..., 0], y + f[..., 1]
    back = cv2.remap(other, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return (back, told) if also is None else (back, told, cv2.remap(also.astype(np.uint8), mx, my, cv2.INTER_NEAREST) > 0)


def voted(free):
    """(blocked mask, how strongly) from the views, the newest first and the others brought to it. A thing blocks the light in every view, at
    the same projector pixel; what only hides the wall from one camera does so in that view alone."""
    import cv2
    dark = [1.0 - f for f in free]
    k = np.ones((3, 3), np.uint8)
    every = np.min([cv2.dilate(d, k) for d in dark], axis=0) if len(dark) > 1 else dark[0]
    mean = np.mean(dark, axis=0)
    solid = (mean > 0.5) & (every > 0.5)
    # stems thinner than the camera can resolve only dim the wall: a long narrow ridge of dimness that every view has
    s = np.minimum(mean, every).astype(np.float32)
    ridge = s - cv2.morphologyEx(s, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    ridge = cv2.GaussianBlur(ridge, (0, 0), 0.8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(((ridge > 0.18) & ~solid).astype(np.uint8), connectivity=8)
    top = np.zeros(n)
    np.maximum.at(top, lab.ravel(), ridge.ravel())
    long_ = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = (top > 0.32) & (long_ > 30) & (stats[:, cv2.CC_STAT_AREA] < 9 * long_)
    keep[0] = False
    solid = solid | keep[lab]
    # and the other way round: a hole in a leaf too small to be seen fully lit is a spot of light inside the dark
    light = 1.0 - np.max(dark, axis=0) if len(dark) > 1 else 1.0 - s
    light = np.maximum(light, 1.0 - cv2.GaussianBlur(s, (0, 0), 0.8))
    spot = light - cv2.morphologyEx(cv2.copyMakeBorder(light, 8, 8, 8, 8, cv2.BORDER_REPLICATE), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))[8:-8, 8:-8]
    n, lab, stats, _ = cv2.connectedComponentsWithStats((spot > 0.2).astype(np.uint8), connectivity=8)
    top = np.zeros(n)
    np.maximum.at(top, lab.ravel(), spot.ravel())
    inside = cv2.erode(solid.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=1) > 0
    within = np.bincount(lab.ravel(), (inside & (lab > 0)).ravel(), n) / np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
    hole = (top > 0.35) & (within > 0.3) & (stats[:, cv2.CC_STAT_AREA] >= 12) & (stats[:, cv2.CC_STAT_AREA] < 500)
    hole[0] = False
    return solid & ~hole[lab], s


def _line_between(Ha, Hb):
    """(line, how sure) where two walls meet, as (nx, ny, c) of projector pixels, from their planes as one view sees them: the pixels both planes
    put at the same place of the photo. None when they are nearly the same plane from there."""
    M = np.linalg.solve(Hb, Ha)
    M = M / np.cbrt(np.linalg.det(M))
    e = np.linalg.eigvals(M)
    i, j = min(((0, 1), (0, 2), (1, 2)), key=lambda q: abs(e[q[0]] - e[q[1]]))
    u, s, vt = np.linalg.svd(M - np.eye(3) * ((e[i] + e[j]) / 2).real)
    n, apart = np.hypot(*vt[0, :2]), abs(e[3 - i - j] - (e[i] + e[j]) / 2)
    return (vt[0] / n, float(apart)) if n > 1e-9 and apart > 0.04 else None


def seams(walls, nearest, near, g, reach=30):
    """{(a, b): line} for the walls that meet in a corner: computed from their planes, and used only where it runs along the border that
    was seen. Three walls that meet do so in one point."""
    import cv2
    n, out, spots = len(walls), {}, {}
    for a in range(n):
        for b in range(a + 1, n):
            touch = (nearest == a) & (cv2.dilate((nearest == b).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (near[a] < reach) & (near[b] < reach)
            ys, xs = np.nonzero(touch)
            if len(xs) < 60:
                continue
            p = np.stack([xs + 0.5, ys + 0.5, np.ones(len(xs))], 1)
            # an old wall is not quite flat: the planes beside this border say where it runs, not those of the whole walls
            cell, tries = g["cell"], []
            strip = cv2.resize(cv2.distanceTransform((~touch).astype(np.uint8), cv2.DIST_L2, 5), g["there"][0].shape[::-1], interpolation=cv2.INTER_AREA)
            for at, by, there, Ha, Hb in zip(g["at"], g["by"], g["there"], walls[a]["H"], walls[b]["H"]):
                pair = []
                for wall, H in ((walls[a], Ha), (walls[b], Hb)):
                    m = wall["cells"] & there & (strip > 1.0 * cell) & (strip < 25.0 * cell)
                    here = cv2.findHomography(by[m], at[m], cv2.RANSAC, 0.8)[0] if m.sum() > 150 else None
                    pair.append(H if here is None else here)
                if pair[0] is not None and pair[1] is not None:
                    tries.append(_line_between(*pair))
            tries = [q for q in tries if q is not None]
            good = [(q, s) for q, s in tries if (np.abs(p @ q) < 25.0).mean() > 0.6]
            if not good:
                continue
            best = max(good, key=lambda v: v[1])[0]                   # a view that sees the corner steeply knows the line far better
            q = np.sum([v * np.sign(v[:2] @ best[:2]) * s ** 4 for v, s in good], axis=0)
            q /= np.hypot(*q[:2])
            out[(a, b)], spots[(a, b)] = q, p[np.abs(p @ q) < 25.0][:, :2]
    for a in range(n):
        for b in range(a + 1, n):
            for c in range(b + 1, n):
                three = [q for q in ((a, b), (b, c), (a, c)) if q in out]
                if len(three) < 3:
                    continue
                L = np.array([out[q] for q in three])
                x = np.linalg.lstsq(L[:, :2], -L[:, 2], rcond=None)[0]
                if np.abs(L @ [*x, 1.0]).max() > 12.0:
                    continue
                for q in three:                                       # each turned about its far end so that it runs through the point
                    d = spots[q] - x
                    far = x + d[np.argmax(np.hypot(*d.T))]
                    far = far - out[q][:2] * (far @ out[q][:2] + out[q][2])
                    m = np.array([-(far - x)[1], (far - x)[0]]) / max(np.hypot(*(far - x)), 1e-9)
                    m *= np.sign(m @ out[q][:2])
                    out[q] = np.array([*m, -m @ x])
    return out


def _brightest(seen, n):
    """Per wall its brightness from whichever view sees it unhidden there, all brought to the first view's scale."""
    out = []
    for k in range(n):
        have = [s["light"][k] for s in seen if s["light"][k] is not None]
        if not have:
            out.append(None)
            continue
        first = have[0]
        for v in have[1:]:
            both = (first > 200) & (v > 200)
            first = np.maximum(first, v * float(np.median(first[both][::50] / v[both][::50]))) if both.sum() > 5000 else first
        out.append(first)
    return out


def carried(front, back):
    """Where the edge between two areas comes near the picture's frame at a shallow angle and then breaks off (a wedge a few px thin is seen by nothing), it goes on along its own line
    until it meets the frame. Changes both masks."""
    for turned in (lambda m: m, lambda m: m[::-1], lambda m: m.T, lambda m: m.T[::-1]):
        for flip in (1, -1):
            f, b = turned(front)[:, ::flip], turned(back)[:, ::flip]        # views: the frame is the first row, the edge runs to the right
            strip = b[:FRAME]
            deep = np.where(strip.all(0), 0, np.argmin(strip, 0))           # how thick the wedge is in each column
            cols = np.arange(b.shape[1])
            deep = np.where(f[np.minimum(deep, FRAME - 1), cols], deep, 0)  # and that the other area begins right below it
            for x0 in np.nonzero((deep[:-1] >= 3) & (deep[1:] == 0) & f[0, 1:])[0]:
                x = np.arange(max(x0 - 90, 0), max(x0 - 6, 0))              # the last few px bend towards the break
                x = x[deep[x] > 0]
                if len(x) < 40:
                    continue
                m, c = np.polyfit(x, deep[x], 1)
                if not -0.6 < m < -0.02 or np.abs(np.polyval((m, c), x) - deep[x]).mean() > 2.0:
                    continue
                on = np.arange(x0 - 6, min(int(np.ceil(-c / m)), x0 + ALONG, b.shape[1] - 1) + 1)
                want = np.clip(np.round(m * on + c), 0, FRAME)
                part = (np.arange(FRAME)[:, None] < want[None]) & f[:FRAME, on]
                b[:FRAME, on] |= part
                f[:FRAME, on] &= ~part


def grounds(which, walls, g, light=None, blocked=None, reach=48):
    """(each wall's whole area as a mask, the seams). A wall goes on behind the things before it. Two walls that meet in a corner end at the
    line their planes give; where one hangs before the other, the change of brightness is the edge."""
    import cv2
    n, (h, w) = len(walls), which.shape
    clean = which.copy()
    for k in range(n):                                                 # crumbs of one wall inside another
        count, lab, stats, _ = cv2.connectedComponentsWithStats((which == k).astype(np.uint8), connectivity=4)
        small = np.isin(lab, [c for c in range(1, count) if stats[c, cv2.CC_STAT_AREA] < 4000])
        clean[small] = -1
    near = np.stack([cv2.distanceTransform((clean != k).astype(np.uint8), cv2.DIST_L2, 5) for k in range(n)])
    nearest = np.argmin(near, 0)
    lines = seams(walls, nearest, near, g)
    x, y = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    # beside a corner: on which side of every line that matters here does the pixel lie?
    here = near < 60.0
    score = np.where(here, 1e9, -1e9)
    for (a, b), q in lines.items():
        ys, xs = np.nonzero((nearest == a) & (near[a] < 1) & (near[b] < 60))
        side = np.sign(np.median(q[0] * (xs + 0.5) + q[1] * (ys + 0.5) + q[2])) if len(xs) else 1.0
        d = side * (q[0] * x + q[1] * y + q[2])
        both = here[a] & here[b]
        score[a] = np.where(both, np.minimum(score[a], d), score[a])
        score[b] = np.where(both, np.minimum(score[b], -d), score[b])
    ruled = (score > -1e9).sum(0) >= 2
    ruled &= (np.abs(score) < 1e8).sum(0) >= 2
    nearest = np.where(ruled, np.argmax(score, 0), nearest)
    frame = np.minimum(np.minimum(x, w - x), np.minimum(y, h - y))
    for a in range(n):                                                 # one thing before another in nearly the same plane
        for b in range(a + 1, n):
            # beside the picture's frame a wedge between edge and frame is soon too thin to be known as its wall by its plane, but its light still shows it: there it is looked at
            # further along. Otherwise an edge that runs out at a shallow angle would be broken off and jump to the frame
            by = np.where(frame < FRAME, ALONG, 60.0)
            band = (near[a] < by) & (near[b] < by) & ((nearest == a) | (nearest == b))
            if (a, b) in lines or light is None or light[a] is None or light[b] is None or band.sum() < 500:
                continue
            front = a if walls[a]["share"] < walls[b]["share"] else b
            v = cv2.GaussianBlur(np.log(np.maximum(light[front], 1.0)), (0, 0), 1.0)
            level = []
            for k in (a, b):
                m = ((clean == k) & (near[b if k == a else a] > 10)).astype(np.float32)
                q, left = np.zeros((h, w), np.float32), np.ones((h, w), np.float32)
                for size in (91, 2 * ALONG + 1):                       # from nearby where there is any, else from further off
                    share = cv2.blur(m, (size, size))
                    k_ = np.clip(share / 0.02, 0, 1) * left
                    q, left = q + k_ * cv2.blur(v * m, (size, size)) / np.maximum(share, 1e-5), left - k_
                level.append(q / np.maximum(1 - left, 1e-3))
            if np.median(np.abs(level[0] - level[1])[band]) < 0.25:
                continue
            is_a = np.abs(v - level[0]) < np.abs(v - level[1])
            # what stands before the edge says nothing about it: there it is carried on from both sides
            seen = np.ones((h, w), np.float32) if blocked is None else (cv2.dilate(blocked.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).astype(np.float32)
            is_a, sure, left = is_a.astype(np.float32), np.zeros((h, w), np.float32), np.ones((h, w), np.float32)
            for by in (3.0, 12.0, 40.0):
                n_ = cv2.GaussianBlur(seen, (0, 0), by)
                k_ = np.clip(n_ / 0.3, 0, 1) * left
                sure, left = sure + k_ * cv2.GaussianBlur(is_a * seen, (0, 0), by) / np.maximum(n_, 1e-4), left - k_
            nearest = np.where(band, np.where(sure > 0.5 * (1 - left), a, b), nearest)
    lit_ = (which >= 0).astype(np.uint8)
    big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    whole = cv2.morphologyEx(cv2.copyMakeBorder(lit_, reach, reach, reach, reach, cv2.BORDER_REPLICATE), cv2.MORPH_CLOSE, big)[reach:-reach, reach:-reach] > 0
    masks = [(nearest == k) & whole for k in range(n)]
    for a in range(n):
        for b in range(n):
            if a != b and (min(a, b), max(a, b)) not in lines:
                carried(masks[a], masks[b])
    out = []
    for m in masks:
        count, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
        out.append(np.isin(lab, [c for c in range(1, count) if stats[c, cv2.CC_STAT_AREA] >= 400]))
    return out, lines


def picture_of(view, size, step=2):
    """The view's photo as the projector sees it, RGB uint8: each pixel shows what the projector pixel falls on. Holes are filled from round
    about. None without a photo."""
    import cv2
    photo = view.get("photo")
    if photo is None:
        return None
    photo = np.asarray(photo, np.float32)
    if photo.ndim == 2:
        photo = np.repeat(photo[..., None], 3, 2)
    w, h = size[0] // step + 1, size[1] // step + 1
    ys, xs = np.nonzero(view["ok"])
    i = np.clip(view["px"][ys, xs] / step, 0, w - 1).astype(int) + w * np.clip(view["py"][ys, xs] / step, 0, h - 1).astype(int)
    n = np.bincount(i, minlength=w * h).reshape(h, w).astype(np.float32)
    s = np.stack([np.bincount(i, photo[ys, xs, c], w * h) for c in range(3)], -1).reshape(h, w, 3).astype(np.float32)
    out, left = np.zeros_like(s), np.ones((h, w), np.float32)
    for by in (0.7, 2.0, 6.0, 20.0):
        m = cv2.GaussianBlur(n, (0, 0), by)
        sure = np.clip(m / 0.15, 0, 1) * left
        out += cv2.GaussianBlur(s, (0, 0), by) / np.maximum(m, 1e-4)[..., None] * sure[..., None]
        left -= sure
    return cv2.resize(np.clip(out, 0, 255).astype(np.uint8), None, fx=step, fy=step, interpolation=cv2.INTER_LINEAR)[:size[1], :size[0]]


def flats_in(view, lens, blocked, cell):
    """The flat things among what stands in front, from the newest scan alone: in older ones they may have stood elsewhere."""
    import cv2

    from . import planes as P
    g = P.gather([view], None if lens is None else [lens], cell)
    rows, cols = g["there"][0].shape
    share = cv2.resize(blocked.astype(np.float32), None, fx=1 / cell, fy=1 / cell, interpolation=cv2.INTER_AREA)
    share = cv2.copyMakeBorder(share, 0, max(rows - share.shape[0], 0), 0, max(cols - share.shape[1], 0), cv2.BORDER_REPLICATE)[:rows, :cols]
    g["there"][0] = g["there"][0] & (share > 0.6)
    if g["there"][0].sum() < 60:
        return []
    return [t for t in P.joined(P.planes(g, tol=0.9, most=8, least=0.02), g) if t["share"] > 0.004]


def objects(blocked, small=(), cell=8, picture=None, least=LEAST, most=24, unseen=None):
    """The things in front, one mask each. `small`: flat parts that are no wall (a box, a picture): each grows from its cells to the nearest
    edge in the picture (see picture_of)."""
    import cv2
    h, w = blocked.shape
    blocked = blocked.copy()
    thick = cv2.morphologyEx(blocked.astype(np.uint8), cv2.MORPH_OPEN, np.ones((17, 17), np.uint8))
    rim = np.zeros_like(blocked)
    rim[8:-8, 8:-8] = True
    blocked &= rim | cv2.dilate(thick, np.ones((21, 21), np.uint8)).astype(bool)          # slivers along the picture's edge are no things
    blocked = cv2.morphologyEx(blocked.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    marks, m_all = np.zeros((h, w), np.int32), []
    for t in small:
        m = _upsampled(cv2.morphologyEx(t["cells"].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cell, (w, h)).astype(bool) & blocked
        if m.sum() > 4 * least:
            m_all.append(m)
    claimed = np.any(m_all, axis=0) if m_all else np.zeros_like(blocked)
    for k, m in enumerate(m_all, 2):
        core = next((c for c in (cv2.erode(m.astype(np.uint8), np.ones((by, by), np.uint8)) for by in (17, 9, 5, 1)) if c.sum() > 0.3 * m.sum()), m)
        marks[core > 0] = k
    if m_all:
        away = cv2.dilate(claimed.astype(np.uint8), np.ones((33, 33), np.uint8)) == 0
        marks[away | ~blocked] = 1                                        # what is surely none of them
        if picture is not None:
            look = cv2.bilateralFilter(picture, 7, 25, 5)
            marks = cv2.watershed(np.ascontiguousarray(look), marks.copy())
            line = marks == -1
            marks[line] = cv2.dilate(np.where(line, 0, marks).astype(np.uint8), np.ones((3, 3), np.uint8))[line]
        else:
            for k, m in enumerate(m_all, 2):
                marks[m] = k
    out, rest = [], blocked.copy()
    for k in range(2, len(m_all) + 2):
        m = cv2.morphologyEx(((marks == k) & blocked).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        count, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        if count > 1:
            m = lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            if m.sum() > 4 * least:
                out.append(dict(mask=m, flat=True))
                rest &= ~m
    # a body (furniture) is thick: it is taken from the leaves and stems that touch it
    # (what nobody saw inside it, and the flat things on it, do not make it thin)
    full = rest | np.any([o["mask"] for o in out] or [np.zeros_like(rest)], axis=0) | (unseen if unseen is not None else False)
    thick = cv2.morphologyEx(cv2.copyMakeBorder(full.astype(np.uint8), 80, 80, 80, 80, cv2.BORDER_REPLICATE), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101)))[80:-80, 80:-80]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(thick, connectivity=8)
    for c in range(1, n):
        if stats[c, cv2.CC_STAT_AREA] > 0.01 * rest.size:
            m = cv2.dilate((lab == c).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))).astype(bool) & rest
            if m.sum() > 4 * least:
                out.append(dict(mask=m, flat=False))
                rest &= ~m
    n, lab, stats, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=8)
    for c in sorted(range(1, n), key=lambda c: -stats[c, cv2.CC_STAT_AREA]):
        x, y, bw, bh, a = stats[c]
        rim_ = x <= 8 or y <= 8 or x + bw >= w - 8 or y + bh >= h - 8
        if a > (4 * least if rim_ else least) and len(out) < most:
            out.append(dict(mask=lab == c, flat=False))
    for o in out:
        o["area"] = float(o["mask"].mean())
    out.sort(key=lambda o: -o["area"])
    for k, o in enumerate(out, 1):
        o["name"] = f"Thing {k}"
    return out


def snapped(q, free, reach=3.0):
    """Closed dense curve q moved onto the line where the newest scan's light falls to half, wherever that lies within `reach` px; elsewhere (a
    border between two things, a stem too thin to darken a pixel) it stays with its neighbours. A mask alone is a pixel too wide or too narrow."""
    import cv2
    n = len(q)
    if n < 12:
        return q
    k = 3
    way = np.roll(q, -k, 0) - np.roll(q, k, 0)
    out = np.stack([way[:, 1], -way[:, 0]], 1) / np.maximum(np.hypot(*way.T), 1e-6)[:, None]
    s = np.arange(-reach, reach + 0.01, 0.25)
    at = [(q[:, None, c] + out[:, None, c] * s - 0.5).astype(np.float32) for c in (0, 1)]
    v = np.concatenate([cv2.remap(free, a, b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        for a, b in zip(np.array_split(at[0], n // 30000 + 1), np.array_split(at[1], n // 30000 + 1))])
    lo, hi = v[:, :-1], v[:, 1:]
    # which way is out of the thing is the same along the whole curve: the way it gets lighter
    if np.median(v[:, -1] - v[:, 0]) >= 0:
        cross = (lo < 0.5) & (hi >= 0.5)
    else:
        cross = (lo >= 0.5) & (hi < 0.5)
    place = np.where(cross, s[:-1] + 0.25 * (0.5 - lo) / np.where(np.abs(hi - lo) < 1e-6, 1e-6, hi - lo), np.inf)
    best = place[np.arange(n), np.argmin(np.abs(place), 1)]
    known = np.isfinite(best)
    if known.sum() < 8:
        return q
    # a single stray crossing does not pull the curve: the middle of five neighbours, and smooth over the gaps
    ring = lambda a: np.concatenate([a[-40:], a, a[:40]])
    five = np.stack([np.roll(np.where(known, best, np.nan), m) for m in (-2, -1, 0, 1, 2)])
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            d = np.where(known, np.nanmedian(five, 0), 0.0)
    w = np.exp(-0.5 * (np.arange(-40, 41) / 1.2) ** 2) + 1e-3 * np.exp(-0.5 * (np.arange(-40, 41) / 12.0) ** 2)
    num, den = (np.convolve(ring(a), w, "same")[40:40 + n] if n > 0 else a for a in (d * known, known.astype(float)))
    return q + out * (num / np.maximum(den, 1e-9))[:, None] * np.clip(den / (2e-3), 0, 1)[:, None]


def rings(mask, fine=1.0, soft=1.5, least=60, free=None):
    """[(points (n, 2) in projector px, True for a hole)]: closed curves that follow the mask to about `fine` px; with `free` (how surely each
    pixel reaches a wall) to the exact line between light and dark."""
    import cv2
    pad = 4 + int(3 * soft)                                            # what runs to the picture's edge goes on past it, and is cut there
    up = cv2.GaussianBlur(cv2.copyMakeBorder(mask.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_REPLICATE), (0, 0), soft) > 0.5
    up[:pad - 1], up[-pad + 1:], up[:, :pad - 1], up[:, -pad + 1:] = False, False, False, False
    found, tree = cv2.findContours(up.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c, t in zip(found, tree[0] if tree is not None else ()):
        if cv2.contourArea(c) < (least if t[3] < 0 else min(least, 20)):              # a small hole counts: light through it falls on the wall
            continue
        q = c[:, 0].astype(float) - (pad - 0.5)
        if free is not None:
            for _ in range(2):                                          # the first time from a staircase of pixels, then from a smooth curve
                q = snapped(q, free)
                q = (np.roll(q, 2, 0) + 2 * np.roll(q, 1, 0) + 3 * q + 2 * np.roll(q, -1, 0) + np.roll(q, -2, 0)) / 9
        q = cv2.approxPolyDP(q[:, None].astype(np.float32), fine, True)
        if len(q) >= 3:
            out.append((np.clip(q[:, 0].astype(float), 0, (mask.shape[1], mask.shape[0])), bool(t[3] >= 0)))
    return out


def roles(walls, areas, lines, seen):
    """What each wall is in the room: "ceiling" when everything it meets lies below it and it reaches the top of the picture; "cloth" when it lies
    nearly in the plane of another wall beside it, but nearer; else "wall". Seen from the usual place: a projector that stands upright."""
    import cv2
    n, out = len(walls), []
    h, w = areas[0].shape if n else (0, 0)
    y, x = np.mgrid[0:h:8, 0:w:8]
    for k in range(n):
        role, mine = "wall", areas[k][::8, ::8]
        met = [(q, key) for key, q in lines.items() if k in key]
        if met and areas[k][:12].any(1).any():
            above = []
            for q, _ in met:
                side = np.median((q[0] * x + q[1] * y + q[2])[mine]) if mine.any() else 0.0
                above.append(abs(q[1]) > 0.3 and side * np.sign(q[1]) < 0)            # the smaller y lies on its side
            if all(above):
                role = "ceiling"
        out.append(role)
    for a in range(n):
        for b in range(n):
            if a == b or (min(a, b), max(a, b)) in lines or "ceiling" in (out[a], out[b]):
                continue
            touch = areas[a] & (cv2.dilate(areas[b].astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
            ys, xs = np.nonzero(touch)
            if len(xs) < 200:
                continue
            votes = []
            for v, s in enumerate(seen):
                Ha, Hb = walls[a]["H"][v], walls[b]["H"][v]
                if Ha is None or Hb is None or s["nearer"] is None:
                    continue
                p = np.stack([xs + 0.5, ys + 0.5, np.ones(len(xs))], 1)
                qa, qb = p @ Ha.T, p @ Hb.T
                d = np.median(qa[:, :2] / qa[:, 2:] - qb[:, :2] / qb[:, 2:], 0)
                if 0.4 < np.hypot(*d) < 25:                                      # beside each other in depth, not two ends of a room
                    votes.append(float(d @ s["nearer"]) / max(np.hypot(*s["nearer"]), 1e-6))
            if votes and np.median(votes) > 0.3:
                out[a] = "cloth"
    return out


COLOURS = ((0.3, 0.5, 1.0), (0.95, 0.3, 0.25), (0.25, 0.8, 0.35), (1.0, 0.8, 0.2), (0.85, 0.3, 0.95), (0.2, 0.9, 0.9), (1.0, 0.55, 0.15), (0.6, 0.95, 0.6),
           (1.0, 0.5, 0.75), (0.7, 0.7, 1.0))


def surfaces(walls, areas, things, size, front=0, free=None, what=None):
    """Stage's surfaces: a picture lies upright and undistorted on each wall as view `front` sees it, and upright in each thing's box."""
    import cv2

    from ..mapping import cutout as K, surfaces as S
    out, used, count = [], [], {}

    def _colour(mask):
        """The colour least like those of what it lies on or beside."""
        m = mask[::4, ::4]
        beside = [c for u, c in used if (u & m).any()]
        rare = [sum(c == list(o) for _, c in used) for o in COLOURS]
        apart = [min([sum((a - b) ** 2 for a, b in zip(c, o)) for c in beside], default=1.0) for o in COLOURS]
        return COLOURS[max(range(len(COLOURS)), key=lambda k: min(apart[k], 0.35) - 0.05 * rare[k])]

    def add(name, corners, mask, smallest, soft=1.5, fine=1.0, free=None):
        r = rings(mask, fine, soft, smallest, free)
        while sum(len(q) for q, _ in r) > K.MAX_POINTS or len(r) > K.MAX_RINGS:
            fine, smallest = fine * 1.3, smallest * 1.5
            r = rings(mask, fine, soft, smallest, free)
        if not r:
            return
        limit = [[float(np.clip(x, -0.49 * size[0], 1.49 * size[0])), float(np.clip(y, -0.49 * size[1], 1.49 * size[1]))] for x, y in np.round(corners, 2)]
        if not S.is_convex(limit):
            x0, y0, x1, y1 = S.bbox([p for q, _ in r for p in q])
            limit = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        cut = K.clean(dict(rings=[q.tolist() for q, _ in r]), size)
        out.append(dict(S.new_surface(len(out) + 1, size, name, limit), cut=cut, color=list(_colour(mask))))
        used.append((cv2.dilate(mask[::4, ::4].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, out[-1]["color"]))
    for k, (w, m) in enumerate(zip(walls, areas), 1):
        H = next((h for h in [w["H"][front], *w["H"]] if h is not None), None)
        ys, xs = np.nonzero(m[::4, ::4])
        if len(xs) == 0 or H is None:
            continue
        q = cv2.perspectiveTransform(np.stack([xs * 4.0 + 2, ys * 4.0 + 2], 1)[:, None], H)[:, 0]
        # a little larger than the wall, so that no edge of the picture shows
        (x0, y0), (x1, y1) = q.min(0) - 3, q.max(0) + 3
        role = what[k - 1] if what else "wall"
        count[role] = count.get(role, 0) + 1
        alone = role != "wall" and what.count(role) == 1
        before = len(out)
        add(role.capitalize() + ("" if alone else f" {count[role]}"), cv2.perspectiveTransform(np.array([[(x0, y0)], [(x1, y0)], [(x1, y1)], [(x0, y1)]]), np.linalg.inv(H))[:, 0], m, 2000)
        if len(out) > before:
            out[-1]["role"] = role
    for t in things:
        ys, xs = np.nonzero(t["mask"])
        x0, y0, x1, y1 = xs.min() - 1.0, ys.min() - 1.0, xs.max() + 2.0, ys.max() + 2.0
        add(t["name"], np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]), t["mask"], 60, 0.8, 0.4, free)
        if out and out[-1]["name"] == t["name"]:
            out[-1]["role"] = "object"
            out[-1]["look"] = "film"                                    # while a room look runs over the walls, the things keep the show
    return out


def _calm(free):
    import cv2
    return cv2.GaussianBlur(free.astype(np.float32), (0, 0), 0.7)


def scene(views, lenses=None, front=0):
    """(surfaces, dict(walls, areas, things, free, which)) of scans that belong together. An empty list when nothing flat was found."""
    from . import planes as P
    g, size = P.gather(views, lenses), tuple(views[0]["size"])
    flat = P.joined(P.planes(g), g)
    if not flat:
        return [], dict(walls=[], areas=[], things=[], free=None, which=None, roles=[], unseen=None, moves=[], seams={})
    walls, _ = walls_of(flat, g)
    seen, which = looks(views, walls, g)
    free, moves, proof = [seen[0]["free"]], [], seen[0]["shadow"] | seen[0]["body"]
    for s in seen[1:]:
        f, told, e = aligned(free[0], s["free"], s["shadow"] | s["body"])
        free.append(f)
        moves.append(told)
        proof |= e
    blocked, strength = voted(free)
    blocked, unseen = proven(blocked, proof)
    unseen[:6], unseen[-6:], unseen[:, :6], unseen[:, -6:] = False, False, False, False
    areas, lines = grounds(which, walls, g, _brightest(seen, len(walls)), blocked)
    things = objects(blocked, flats_in(views[0], lenses and lenses[0], blocked, g["cell"]), g["cell"], picture_of(views[0], size), unseen=unseen)
    what = roles(walls, areas, lines, seen)
    return surfaces(walls, areas, things, size, front, _calm(np.where(unseen, 1.0, np.minimum(free[0], 1.0))), what), dict(roles=what, walls=walls, areas=areas, things=things, free=1.0 - strength, which=which, moves=moves, seams=lines, unseen=unseen)
