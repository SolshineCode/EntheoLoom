"""From a scan to proposals: which separate things are in the picture, what shape each has, and a fitted surface for each.

    found = propose(scan, lens)        [proposal, ...], the wall first

A proposal is a dict: `key` (a number), `name`, `kind` (wall, flat, curved, shape), `fill` (straight, face, shape), `outline`
(photo pixels), `area` (where the picture goes, in the straightened photo: a rectangle or four corners), `cols`, `rows`,
`surface` (an ordinary mapping surface), `trust` (good, fair, poor), `words`, and numbers in `report`. Nothing is applied here:
every one waits for a person.

How things are told apart: where something stands off the wall, the projector place seen by neighbouring photo pixels jumps.
The jumps cut the picture into pieces. A piece that one perspective explains is flat; one that a few flat faces explain is
split into them; anything else is curved and gets a grid just fine enough.

`fill` says what the picture is fitted to: `straight` looks straight from the camera, inside the piece; `face` runs to the
four corners of the thing itself; `shape` looks straight from the camera and is cut to the thing's outline."""
import numpy as np

from stage.mapping import surfaces as S

from . import fit
from .lens import straight

JUMP = 1.6                     # projector px from one photo pixel to the next, beyond the wall's own slope
SMALL = 0.006                  # share of the lit picture: smaller pieces are not proposed
MOST = 12
FLAT = 0.8                     # projector px (95 % of a piece within it): one perspective explains it
GRIDS = (2, 3, 4, 6, 8, 12)
FINE = 0.6                     # projector px a grid should leave (95 %)
FILLS = ("straight", "face", "shape")


def _perspective(c, p, tol):
    import cv2
    H, m = cv2.findHomography(c, p, cv2.RANSAC, tol, maxIters=600)
    if H is None:
        return None, None
    m = m.ravel() > 0
    H2 = cv2.findHomography(c[m], p[m], 0)[0] if m.sum() > 20 else None
    H = H if H2 is None else H2
    return H, np.linalg.norm(cv2.perspectiveTransform(c[:, None], H)[:, 0] - p, axis=1)


def _data(scan, lens, mask, n=6000, seed=0):
    ys, xs = np.nonzero(mask)
    k = np.random.default_rng(seed).choice(len(xs), min(n, len(xs)), replace=False)
    c = lens.undo(np.stack([xs[k] + 0.5, ys[k] + 0.5], 1))
    return c, np.stack([scan["px"][ys[k], xs[k]], scan["py"][ys[k], xs[k]]], 1).astype(float), xs[k], ys[k]


def _all_residuals(scan, lens, H, mask):
    import cv2
    ys, xs = np.nonzero(mask)
    c = lens.undo(np.stack([xs + 0.5, ys + 0.5], 1))
    r = np.linalg.norm(cv2.perspectiveTransform(c[:, None], H)[:, 0] - np.stack([scan["px"][ys, xs], scan["py"][ys, xs]], 1), axis=1)
    out = np.full(mask.shape, np.inf)
    out[ys, xs] = r
    return out


def _pieces(mask, smallest):
    """Connected parts of a mask, biggest first, as masks."""
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    order = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    return [lab == i for i in order if stats[i, cv2.CC_STAT_AREA] >= smallest]


def cut(scan, lens):
    """The trusted pixels without those at a jump."""
    import cv2
    ok = scan["ok"]
    c, p, _, _ = _data(scan, lens, ok)
    H, _ = _perspective(c, p, 2.0)
    h, w = ok.shape
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    flat = cv2.perspectiveTransform(lens.undo(np.stack([xx.ravel(), yy.ravel()], 1))[:, None], H)[:, 0].reshape(h, w, 2)
    jump = np.zeros(ok.shape, bool)
    for k, v in enumerate((scan["px"], scan["py"])):
        r = v - flat[..., k]
        for axis in (0, 1):
            d = np.abs(np.diff(r, axis=axis)) > JUMP
            pad = [(0, 0), (0, 0)]
            pad[axis] = (0, 1)
            a = np.pad(d, pad)
            jump |= a | np.roll(a, 1, axis=axis)
    keep = ok & ~jump
    return cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)


def _faces(scan, lens, piece, smallest):
    """A piece as flat faces: [mask] when one or a few perspectives explain nearly all of it, else None."""
    import cv2
    c, p, _, _ = _data(scan, lens, piece)
    H, r = _perspective(c, p, FLAT)
    if H is not None and np.percentile(r, 95) < FLAT:
        return [piece]
    left, out, total = piece.copy(), [], piece.sum()
    for _ in range(4):
        if left.sum() < smallest:
            break
        c, p, _, _ = _data(scan, lens, left)
        H, _ = _perspective(c, p, FLAT)
        if H is None:
            return None
        near = _all_residuals(scan, lens, H, left) < 1.2 * FLAT
        near = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
        big = _pieces(near, smallest)
        if not big:
            break
        out.append(big[0])
        left &= ~cv2.dilate(big[0].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    # a gently curved thing also falls into flat strips: faces must be few, explain nearly everything, and meet at an angle
    if len(out) < 2 or sum(m.sum() for m in out) < 0.9 * total or not _angled(scan, lens, out):
        return None
    return out


def _angled(scan, lens, faces):
    """Every face continues the biggest one badly: carried on over its neighbour it is soon many pixels off."""
    c, p, _, _ = _data(scan, lens, faces[0], 3000)
    H, _ = _perspective(c, p, FLAT)
    return all(np.nanpercentile(np.where(np.isfinite(r := _all_residuals(scan, lens, H, m)), r, np.nan), 80) > 6 * FLAT for m in faces[1:])


# ---------------------------------------------------------------------------------------------- outlines

def outline(mask, most=8):
    """The outer edge of a mask as 3 to `most` points (photo pixels), and how well they cover it (0..1, overlap over union)."""
    import cv2
    m = cv2.morphologyEx(np.pad(mask.astype(np.uint8), 9), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    found, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    line = max(found, key=cv2.contourArea)
    whole = np.zeros_like(m)
    cv2.drawContours(whole, [line], -1, 1, -1)
    round_ = cv2.arcLength(line, True)
    best = None
    for eps in np.geomspace(0.002, 0.12, 40) * round_:
        q = cv2.approxPolyDP(line, eps, True).reshape(-1, 2)
        if 3 <= len(q) <= most and S.is_simple([tuple(map(float, v)) for v in q]):
            drawn = np.zeros_like(m)
            cv2.fillPoly(drawn, [q.astype(np.int32)], 1)
            iou = float((drawn & whole).sum() / max((drawn | whole).sum(), 1))
            if best is None or iou > best[1] + 0.004:
                best = (q, iou)
                area, side = float(cv2.contourArea(line) - cv2.contourArea(q)), cv2.arcLength(q, True)
                spread = float(np.clip(area / max(side, 1.0), -12.0, 12.0))      # a round thing's points lie on it, its sides inside
    if best is None:
        q = cv2.boxPoints(cv2.minAreaRect(line))
        best, spread = (q, 0.5), 0.0
    # contour points are pixel middles of the edge; the edge itself is half a pixel further out
    q = best[0].astype(float) - 9 + 0.5
    return _grown(q, 0.5 + spread), best[1]


def _grown(q, by):
    """A polygon with every side moved outwards."""
    n, sign = len(q), 1.0 if S.signed_area(q.tolist()) > 0 else -1.0
    out = []
    for i in range(n):
        a, b, c = q[i - 1], q[i], q[(i + 1) % n]
        u, v = (b - a) / max(np.linalg.norm(b - a), 1e-9), (c - b) / max(np.linalg.norm(c - b), 1e-9)
        n1, n2 = sign * np.array([u[1], -u[0]]), sign * np.array([v[1], -v[0]])
        m = n1 + n2
        out.append(b + by * m / max(1 + n1 @ n2, 0.3))
    return np.array(out)


def corners_in_order(q):
    """Four points as top left, top right, bottom right, bottom left."""
    q = np.array(q, float)
    m = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - m[1], q[:, 0] - m[0]))]           # clockwise on the screen
    return np.roll(q, -int(np.argmin(q.sum(1))), axis=0)


def inside(points, shape):
    """The photo pixels inside a polygon."""
    import cv2
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.rint(np.array(points) * 16 - 8).astype(np.int32)], 1, shift=4)
    return m.astype(bool)


# ---------------------------------------------------------------------------------------------- proposals

def _straight_area(mask, lens):
    """The biggest upright rectangle of the straightened view inside a mask of the photo; any shape near the picture's."""
    import cv2
    h, w = mask.shape
    if lens.bend:
        yy, xx = np.mgrid[0:h, 0:w] + 0.5
        q = lens.redo(np.stack([xx, yy], -1)).astype(np.float32) - 0.5
        mask = cv2.remap(mask.astype(np.uint8), q[..., 0], q[..., 1], cv2.INTER_NEAREST).astype(bool)
    return fit.rectangle(mask)


def edge_of(scan):
    """Everything outside what the projector lights at all (things and shadows inside its picture do not count)."""
    import cv2
    found, _ = cv2.findContours(scan["ok"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m = np.zeros(scan["ok"].shape, np.uint8)
    cv2.drawContours(m, found, -1, 1, -1)
    return m == 0


def build(scan, lens, p):
    """Fit (again) the surface of a proposal from its outline, fill and grid. Changes p; ValueError when it cannot."""
    use = p.pop("mask", None)
    if use is None:
        use = inside(p["outline"], scan["ok"].shape)
    use = use & scan["ok"]
    line = lens.undo(np.array(p["outline"], float))
    if p["fill"] == "straight":
        area = _straight_area(inside(p["outline"], use.shape) & (scan["ok"] | ~edge_of(scan)), lens)
    elif p["fill"] == "face":
        if len(line) != 4:
            raise ValueError("a face has four corners; choose another way to fill it")
        area = corners_in_order(line).tolist()
    else:
        (x0, y0), (x1, y1) = line.min(0), line.max(0)
        area = (float(x0), float(y0), float(x1), float(y1))
    n = p.get("cols"), p.get("rows")
    tries = [n] if n[0] and n[1] else [(1, 1)] + [(g, g) for g in GRIDS]
    got = None
    for cols, rows in tries:
        try:
            surf, rep = fit.grid(scan, area, cols, rows, lens=lens, use=use)
        except ValueError as ex:
            if got is None and (cols, rows) == tries[-1]:
                raise
            got = got or ex
            continue
        if isinstance(got, tuple) and rep["residual_p95"] > 0.8 * got[1]["residual_p95"]:
            continue                                               # finer, but hardly nearer: noise, not shape
        got = (surf, rep, cols, rows)
        if rep["residual_p95"] <= FINE:
            break
    if not isinstance(got, tuple):
        raise got
    surf, rep, p["cols"], p["rows"] = got
    surf["name"] = p["name"]
    if p["fill"] == "shape":
        import cv2
        st = cv2.perspectiveTransform(line[:, None], fit.square(area))[:, 0]
        q = fit.places(surf, st)
        w, h = scan["size"]
        pts = [[float(np.clip(x, -0.49 * w, 1.49 * w)), float(np.clip(y, -0.49 * h, 1.49 * h))] for x, y in q]
        if not S.is_simple(pts):
            raise ValueError("the outline crosses itself on the projector")
        surf.update(shape="poly", mask=pts)
    lit = inside(p["outline"], use.shape) & (scan["white"] - scan["black"] >= 14.0)
    share = float((lit & scan["ok"]).sum() / max(lit.sum(), 1))
    sigma = float(np.median(scan["sigma"][use])) if use.any() else 9.9
    p.update(area=np.array(area, float).tolist(), surface=surf, report=dict(rep, measured=round(share, 3), sigma=round(sigma, 3)))
    p["trust"], p["words"] = _trust(p)
    return p


def _trust(p):
    r, why = p["report"], []
    if r["measured"] < 0.8:
        why.append(f"only {r['measured']:.0%} of it could be measured")
    if r["sigma"] > 0.5:
        why.append("the stripes were faint there")
    if r["residual_p95"] > 3.0:
        why.append("its shape is finer than the grid can follow")
    if r["folded"]:
        why.append("its grid folds")
    if not why:
        return "good", "Measured well."
    poor = r["measured"] < 0.5 or r["sigma"] > 1.5 or r["residual_p95"] > 8.0 or r["folded"]
    return ("poor" if poor else "fair"), "Check this one: " + ", ".join(why) + "."


def _widened(masks, ok, kinds, by=2):
    """Give back the pixels the cut took along the pieces' edges, without letting them grow into each other."""
    import cv2
    taken = np.zeros(ok.shape, bool)
    for m in masks:
        taken |= m
    for _ in range(by):
        for i, m in enumerate(masks):
            new = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ok & ~taken
            masks[i], taken = m | new, taken | new
    return list(zip(masks, kinds))


def propose(scan, lens=None):
    """See the module. An empty list when nothing usable was measured."""
    lens = lens or straight(scan["ok"].shape[::-1])
    if scan["ok"].sum() < 2000:
        return []
    smallest = max(400, SMALL * scan["ok"].sum())
    parts = []
    for m in _pieces(cut(scan, lens), smallest):
        faces = _faces(scan, lens, m, smallest)
        parts += [(f, "flat" if faces else "curved") for f in faces or [m]]
    parts.sort(key=lambda q: -q[0].sum())
    if parts[0][0].sum() > 0.4 * sum(m.sum() for m, _ in parts):
        parts[0] = (parts[0][0], "wall")
    parts = _widened([m for m, _ in parts], scan["ok"], [k for _, k in parts])
    out, n = [], dict(flat=0, curved=0, wall=0)
    for m, kind in parts[:MOST]:
        n[kind] += 1
        line, cover = outline(m)
        four, cover4 = outline(m, 4)
        if kind == "wall":
            fill = "straight"
        elif len(four) == 4 and cover4 > 0.93 and S.is_convex([tuple(v) for v in four], 1.0):
            line, fill = corners_in_order(four), "face"
        else:
            fill = "shape"
        name = "Wall" if kind == "wall" else f"{'Flat' if kind == 'flat' else 'Curved'} thing {n[kind]}"
        p = dict(key=len(out) + 1, name=name, kind=kind, fill=fill, outline=np.round(line, 2).tolist(), cols=None, rows=None, use=True, mask=m)
        try:
            out.append(build(scan, lens, p))
        except ValueError:
            continue
    return out
