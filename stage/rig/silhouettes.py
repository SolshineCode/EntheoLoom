"""The outlines of things that stand before a wall, from the light that does not arrive there.

A projector pixel that lights a leaf does not light the wall behind it: seen from the projector, the leaf's shadow is hidden exactly behind
the leaf. So nobody has to read the leaf itself, which is dark, glossy and thin. For every projector pixel and every wall the plane tells
where in each photo that light would land; if some camera sees it land there, the pixel is free, and what is left over is the silhouette, with
the holes in a leaf and most stems.

    free, which = lit(views, walls, size)     0..1 how surely each projector pixel reaches a wall, and which one
    things = objects(free, which, small)      [dict(mask, name, area)], biggest first
    rings(mask)                               its outline as smooth closed curves in projector px, holes included
    surfaces, more = scene(views)             all of it from scans to Stage's surfaces: the walls below, the things on top

What no camera can see behind a thing counts as part of it: a second camera position, on the other side, removes that. Parts of a stem
under about three photo pixels are lost."""
import numpy as np

AGREE = 7.0                    # projector px the decoded place may be from the wall's plane
WALL = 0.05                    # share of the projector's picture from which a flat part counts as a wall
LEAST = 500                    # projector px: smaller specks are dropped
SEAM = 13                      # projector px: a gap this narrow between two walls is their seam, not a thing


def walls_of(things, share=WALL):
    """(walls, the smaller flat things) of what planes.joined gives."""
    big = [t for t in things if t["share"] >= share] or things[:1]
    return big, [t for t in things if not any(t is b for b in big)]


def _reach(cells, cell, size, by):
    import cv2
    m = cv2.resize(cells.astype(np.uint8), None, fx=cell, fy=cell, interpolation=cv2.INTER_NEAREST)[:size[1], :size[0]]
    m = cv2.copyMakeBorder(m, 0, size[1] - m.shape[0], 0, size[0] - m.shape[1], cv2.BORDER_REPLICATE)
    # as far as its own convex outline: a wall goes on behind a leaf
    found, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = [c for c in found if cv2.contourArea(c) > 0.002 * m.size]
    out = np.zeros_like(m)
    for c in big:
        cv2.fillPoly(out, [cv2.convexHull(c)], 1)
    return cv2.dilate(out, np.ones((2 * by + 1, 2 * by + 1), np.uint8)).astype(bool)


def lit(views, walls, size, cell):
    """(free 0..1, which wall or -1), both (h, w) of the projector."""
    import cv2
    w, h = size
    x, y = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
    best, which, fits = np.zeros((h, w), np.float32), np.full((h, w), -1, np.int8), np.full((h, w), 1e9, np.float32)
    for n, wall in enumerate(walls):
        reach = _reach(wall["cells"], cell, size, 24)
        own = cv2.resize(wall["cells"].astype(np.uint8), None, fx=cell, fy=cell, interpolation=cv2.INTER_NEAREST)[:h, :w]
        own = cv2.copyMakeBorder(own, 0, h - own.shape[0], 0, w - own.shape[1], cv2.BORDER_REPLICATE)
        away = np.minimum(cv2.distanceTransform(1 - own, cv2.DIST_L2, 5), 100.0)
        for v, H in zip(views, wall["H"]):
            if H is None:
                continue
            with np.errstate(all="ignore"):
                d = H[2, 0] * x + H[2, 1] * y + H[2, 2]
                mx, my = ((H[0, 0] * x + H[0, 1] * y + H[0, 2]) / d).astype(np.float32) - 0.5, ((H[1, 0] * x + H[1, 1] * y + H[1, 2]) / d).astype(np.float32) - 0.5
            span = np.clip(v["white"] - v["black"], 0, 255).astype(np.float32) ** 2.2
            there = lambda a, how=cv2.INTER_LINEAR: cv2.remap(a.astype(np.float32), mx, my, how, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            off = np.hypot(there(v["px"], cv2.INTER_NEAREST) - x, there(v["py"], cv2.INTER_NEAREST) - y)
            on = (off < AGREE) & reach & (there(span) > 200)
            on = cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            # how bright beside its surroundings on the same wall: the edge of a thing is where that falls to half
            light = there(span)
            k = (81, 81)
            usual = cv2.blur(light * on, k) / np.maximum(cv2.blur(on.astype(np.float32), k), 0.02)
            rel = np.clip(light / np.maximum(usual, 1.0), 0, 1.2) * cv2.dilate(on, np.ones((5, 5), np.uint8))
            best = np.maximum(best, rel)
            # a cloth hung before a wall lies within a few pixels of it: a place belongs to the wall whose cells (told apart by their
            # brightness too) are nearest, and only between equals to the plane it fits better
            near = away + 0.5 * off
            take = (rel > 0.5) & (near < fits)
            which[take], fits[take] = n, near[take]
    return best, which


def _seams(blocked, which, n):
    """The narrow gaps where two walls meet."""
    import cv2
    near = [cv2.dilate((which == k).astype(np.uint8), np.ones((2 * SEAM + 1, 2 * SEAM + 1), np.uint8)) for k in range(n)]
    two = np.sum(near, axis=0) >= 2 if n > 1 else np.zeros_like(blocked)
    thick = cv2.morphologyEx(blocked.astype(np.uint8), cv2.MORPH_OPEN, np.ones((SEAM, SEAM), np.uint8))
    return blocked & two & ~cv2.dilate(thick, np.ones((9, 9), np.uint8)).astype(bool)


def objects(free, which, small=(), cell=8, least=LEAST, most=24):
    """The things in front, one mask each. `small`: flat parts that are no wall (a box, a picture): each takes the blocked pixels round it."""
    import cv2
    h, w = free.shape
    blocked = free < 0.5
    blocked &= ~_seams(blocked, which, int(which.max()) + 1)
    rim = np.zeros_like(blocked)
    rim[8:-8, 8:-8] = True
    thick = cv2.morphologyEx(blocked.astype(np.uint8), cv2.MORPH_OPEN, np.ones((17, 17), np.uint8))
    blocked &= rim | cv2.dilate(thick, np.ones((21, 21), np.uint8)).astype(bool)
    blocked = cv2.morphologyEx(blocked.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    out, rest = [], blocked.copy()
    for t in small:
        m = cv2.resize(cv2.morphologyEx(t["cells"].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), None, fx=cell, fy=cell, interpolation=cv2.INTER_NEAREST)[:h, :w]
        m = cv2.copyMakeBorder(m, 0, h - m.shape[0], 0, w - m.shape[1], cv2.BORDER_REPLICATE)
        m = cv2.dilate(m, np.ones((2 * cell + 1, 2 * cell + 1), np.uint8)).astype(bool) & rest
        if m.sum() > 4 * least:
            out.append(dict(mask=m, flat=True))
            rest &= ~m
    n, lab, stats, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=8)
    for c in sorted(range(1, n), key=lambda c: -stats[c, cv2.CC_STAT_AREA]):
        if stats[c, cv2.CC_STAT_AREA] > least and len(out) < most:
            out.append(dict(mask=lab == c, flat=False))
    for o in out:
        o["area"] = float(o["mask"].mean())
    out.sort(key=lambda o: -o["area"])
    for k, o in enumerate(out, 1):
        o["name"] = f"Thing {k}"
    return out


def rings(mask, fine=1.0, soft=1.5, least=60):
    """[(points (n, 2) in projector px, True for a hole)]: closed curves that follow the mask to about `fine` px."""
    import cv2
    pad = 4 + int(3 * soft)                                            # what runs to the picture's edge goes on past it, and is cut there
    up = cv2.GaussianBlur(cv2.copyMakeBorder(mask.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_REPLICATE), (0, 0), soft) > 0.5
    up[:pad - 1], up[-pad + 1:], up[:, :pad - 1], up[:, -pad + 1:] = False, False, False, False
    found, tree = cv2.findContours(up.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c, t in zip(found, tree[0] if tree is not None else ()):
        if cv2.contourArea(c) >= least and len(q := cv2.approxPolyDP(c, fine, True)) >= 3:
            out.append((np.clip(q[:, 0].astype(float) - (pad - 0.5), 0, (mask.shape[1], mask.shape[0])), bool(t[3] >= 0)))
    return out


def grounds(which, n, reach=48):
    """Each wall's whole area: a wall goes on behind the things before it, and neighbours meet in one line. [mask]"""
    import cv2
    clean = which.copy()
    for k in range(n):                                                 # crumbs of one wall inside another
        count, lab, stats, _ = cv2.connectedComponentsWithStats((which == k).astype(np.uint8), connectivity=4)
        small = np.isin(lab, [c for c in range(1, count) if stats[c, cv2.CC_STAT_AREA] < 4000])
        clean[small] = -1
    near = np.stack([cv2.distanceTransform((clean != k).astype(np.uint8), cv2.DIST_L2, 5) for k in range(n)])
    nearest = np.argmin(near, 0)
    out = []
    for k in range(n):
        m = (nearest == k) & (near[k] < reach)
        s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        # what was added past the light on the outside goes again; what was added between things and neighbours stays
        lit_ = cv2.copyMakeBorder((clean == k).astype(np.uint8), reach, reach, reach, reach, cv2.BORDER_REPLICATE)
        big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
        closed = cv2.morphologyEx(lit_, cv2.MORPH_CLOSE, big)[reach:-reach, reach:-reach].astype(bool)
        m &= closed | (np.partition(near, 1, 0)[1] < 16 if n > 1 else False)
        out.append(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, s).astype(bool))
    return out


COLOURS = ((0.3, 0.5, 1.0), (0.95, 0.3, 0.25), (0.25, 0.8, 0.35), (1.0, 0.8, 0.2), (0.85, 0.3, 0.95), (0.2, 0.9, 0.9), (1.0, 0.55, 0.15), (0.6, 0.95, 0.6),
           (1.0, 0.5, 0.75), (0.7, 0.7, 1.0))


def surfaces(walls, areas, things, size, front=0):
    """Stage's surfaces: a picture lies upright and undistorted on each wall as view `front` sees it, and upright in each thing's box."""
    import cv2

    from ..mapping import cutout as K, surfaces as S
    out = []

    def add(name, corners, mask, smallest, soft=1.5):
        fine = 1.0
        r = rings(mask, fine, soft, smallest)
        while sum(len(q) for q, _ in r) > K.MAX_POINTS or len(r) > K.MAX_RINGS:
            fine, smallest = fine * 1.3, smallest * 1.5
            r = rings(mask, fine, soft, smallest)
        if not r:
            return
        limit = [[float(np.clip(x, -0.49 * size[0], 1.49 * size[0])), float(np.clip(y, -0.49 * size[1], 1.49 * size[1]))] for x, y in np.round(corners, 2)]
        if not S.is_convex(limit):
            x0, y0, x1, y1 = S.bbox([p for q, _ in r for p in q])
            limit = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        cut = K.clean(dict(rings=[q.tolist() for q, _ in r]), size)
        out.append(dict(S.new_surface(len(out) + 1, size, name, limit), cut=cut, color=list(COLOURS[len(out) % len(COLOURS)])))
    for k, (w, m) in enumerate(zip(walls, areas), 1):
        H = next((h for h in [w["H"][front], *w["H"]] if h is not None), None)
        ys, xs = np.nonzero(m[::4, ::4])
        if len(xs) == 0 or H is None:
            continue
        q = cv2.perspectiveTransform(np.stack([xs * 4.0 + 2, ys * 4.0 + 2], 1)[:, None], H)[:, 0]
        # a little larger than the wall, so that no edge of the picture shows
        (x0, y0), (x1, y1) = q.min(0) - 3, q.max(0) + 3
        add(f"Wall {k}", cv2.perspectiveTransform(np.array([[(x0, y0)], [(x1, y0)], [(x1, y1)], [(x0, y1)]]), np.linalg.inv(H))[:, 0], m, 2000, 5.0)
    for t in things:
        ys, xs = np.nonzero(t["mask"])
        x0, y0, x1, y1 = xs.min() - 1.0, ys.min() - 1.0, xs.max() + 2.0, ys.max() + 2.0
        add(t["name"], np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]), t["mask"], 60)
    return out


def scene(views, lenses=None, front=0):
    """(surfaces, dict(walls, areas, things, free, which)) of scans that belong together. An empty list when nothing flat was found."""
    from . import planes as P
    g, size = P.gather(views, lenses), tuple(views[0]["size"])
    flat = P.joined(P.planes(g), g)
    if not flat:
        return [], dict(walls=[], areas=[], things=[], free=None, which=None)
    walls, small = walls_of(flat)
    free, which = lit(views, walls, size, g["cell"])
    areas, things = grounds(which, len(walls)), objects(free, which, small, g["cell"])
    return surfaces(walls, areas, things, size, front), dict(walls=walls, areas=areas, things=things, free=free, which=which)
