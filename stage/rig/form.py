"""The form of whatever the projector lights, one value a projector pixel: how far away it is, and whether anything is there at all. For tree trunks, bushes, rocks: no
flat wall is needed. Stage's looks `lamp`, `waves` and `crystals` (stage.mapping.forms) are drawn on it.

    r = lenses(views, known)       the lenses and the webcam's places: from two or more places by themselves (roomfit.solve), or from one with lenses measured before
    f = build(r, views)            Form
    save(f, path); stage.mapping.forms.load(path)

A projector pixel lights one spot only, so one distance a pixel says everything the projector can reach. Distances are in units of the thing's own middle distance.

What is filled: gaps between measured spots, small holes, and the gaps between leaves: with a rough depth, from what is round them. Never a gap through which something
further back was measured, and never anything past the outer edge. Where two scans disagree (a leaf that moved) the answer with more spots stays and the edge there is made soft."""
import json
from typing import NamedTuple

import numpy as np

from . import roomfit as R

VERSION = 1
STRAY = 0.03                   # share of the distance: a spot this far from all its neighbours is a mistake
JUMP = 0.025                   # neighbours further apart than this are two surfaces: nothing is smoothed across
APART = 0.12                   # and this far apart they are two things
LEAST = 60                     # cells: smaller groups of spots are dropped
GAP = 0.02                     # of the picture's width: gaps up to twice this wide, with the thing on both sides, are filled roughly (the insides of a bush)
FLAT_LEAST, FLAT_ROUGH = 0.10, 0.004      # a flat wall: this large a share of the picture, and this even
REST = 0.03                    # walls are left out only when this much else remains


class Form(NamedTuple):
    z: object                  # float32 (rows, cols): depth along the projector's axis, 1 = the thing's middle distance; carried on past the edges
    broad: object              # the same without the fine relief
    here: object               # 0..1: is something here; soft where it moved
    focal: float
    centre: tuple
    size: tuple                # the projector's picture
    step: int                  # projector px a cell
    pieces: object             # int (rows, cols): number of each group, 0 none
    report: dict


# ------------------------------------------------------------------ the lenses

def lenses(views, known=None, say=lambda text: None):
    """known: a room.json as a dict, measured before with the same projector (zoom untouched) and the same webcam."""
    if known is not None:
        return _with(views, known)
    why = None
    for cell in (24, 12):
        try:
            return R.solve(views, cell=cell, doubt=False)
        except R.TooLittle as ex:
            why = why or ex
            if len(views) < 2 or "same place" in str(ex) or "flat wall" in str(ex):
                break
            say("little to go by: looking more closely")
    raise R.TooLittle(f"{why} Or give the lenses of an earlier measurement (--lens room.json): then one scan is enough.")


def _with(views, known):
    import cv2
    P, k = known["projector"], known["cameras"][0]
    P = R.Projector(float(P["focal"]), tuple(P["centre"]), tuple(int(v) for v in P["size"]))
    if P.size != tuple(views[0]["size"]):
        raise ValueError(f"those lenses were measured at {P.size[0]} x {P.size[1]}, the scans are {views[0]['size'][0]} x {views[0]['size'][1]}")
    share, bend = float(k["focal"]) / k["size"][0], float(k["bend"])
    obs = None
    for cell in (24, 12):
        obs, g = R._observations(views, cell)
        if min(len(o[0]) for o in obs) >= R.FEW:
            break
    if min(len(o[0]) for o in obs) < 60:
        raise R.TooLittle("A scan sees too little of the projector's light to work out where the webcam stood.")
    sizes = [(v["ok"].shape[1], v["ok"].shape[0]) for v in views]
    obs, names = R._numbered(obs)
    fit = R._Fit(obs, sizes, P.size)
    poses = []
    for (_, p, c), s in zip(obs, sizes):
        cam = R.Camera(share * s[0], bend, np.eye(3), np.zeros(3), s)
        a, b = P.rays(p)[:, :2], cam.rays(c)[:, :2]
        E, _ = cv2.findEssentialMat(a, b, np.eye(3), cv2.RANSAC, 0.9999, 1.5 / cam.focal, 5000)
        if E is None or E.shape[0] < 3:
            raise R.TooLittle("The webcam's place could not be worked out. Was something moved during the scan?")
        n, rot, t, _ = max((cv2.recoverPose(E[i:i + 3], a, b, np.eye(3)) for i in range(0, len(E), 3)), key=lambda q: q[0])
        poses.append((rot, -(rot.T @ t).ravel()))
    begun = fit.begin(fit.pack(P.focal, P.centre[1], [(share * s[0], bend) for s in fit.kinds], poses))
    if begun is None:
        raise R.TooLittle("The scans do not fit together. Was the projector or the thing moved between them?")
    x, near, cost = fit.run(*begun, 60, keep=range(fit.head))
    x, near = R._unit(fit, x, near)
    P, cams = fit.unpack(x)
    e = np.linalg.norm(fit.errors(x, near), axis=1)
    X = P.rays(fit.p) / near[fit.at][:, None]
    turn = [R._between(X[fit.view == i], cams[i].at) for i in range(len(views))]
    if max(turn) < R.ALIKE:
        raise R.TooLittle(f"The webcam stood almost at the projector's lens (the rays meet at {max(turn):.1f} degrees), so no depth can be told. Put it further to the side: "
                          "at least a quarter of the distance to the thing.")
    return dict(projector=P, cameras=cams, off=[float(np.median(e[fit.view == i])) for i in range(len(views))], angle=turn, cost=float(cost), places=names, near=near, cell=cell, grid=g, fit=fit, x=x,
                apart=R._apart(X, fit, cams) if len(views) > 1 else 0.0, known=True)


# ------------------------------------------------------------------ one distance a cell

def _shift(a, dy, dx, fill):
    """The neighbour (dy, dx) further on of every cell."""
    out = np.full_like(a, fill)
    h, w = a.shape
    if abs(dy) < h and abs(dx) < w:
        out[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)] = a[max(dy, 0):h - max(-dy, 0), max(dx, 0):w - max(-dx, 0)]
    return out


def _square(n, by=1):
    return [(dy * by, dx * by) for dy in range(-n, n + 1) for dx in range(-n, n + 1)]


AROUND = [p for p in _square(1) if p != (0, 0)]


def _step(views):
    """Projector px a cell: about one and a half photo pixels, or cells would stay empty."""
    from .scan import _advance
    a = [np.median(_advance(v["px"], v["py"])[v["ok"]]) for v in views if v["ok"].any()]
    return int(np.clip(np.ceil(1.6 * np.sqrt(max(min(a), 0.1))), 2, 6)) if a else 4


def _medians(z, i, n):
    """(median z, count) of the spots in each of n cells."""
    k = np.lexsort((z, i))
    z = z[k]
    many = np.bincount(i, minlength=n)
    first = np.concatenate([[0], np.cumsum(many)[:-1]])
    out, m = np.zeros(n), many > 0
    out[m] = 0.5 * (z[first[m] + (many[m] - 1) // 2] + z[first[m] + many[m] // 2])
    return out, many


def _agree(z, reach=2):
    """How many of the neighbours lie at the same distance."""
    near = np.zeros(z.shape, int)
    for dy, dx in _square(reach):
        if dy or dx:
            b = _shift(z, dy, dx, 0.0)
            near += (b > 0) & (np.abs(b - z) < STRAY * z)
    return near


def _closed(z, blocked, rounds=2, least=4):
    """Empty cells between spots of one surface get the neighbours' middle distance. Never outside what a closing of the measured cells covers."""
    import cv2
    was = z > 0
    may = cv2.morphologyEx(was.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    for _ in range(rounds):
        s, n, lo, hi = np.zeros(z.shape), np.zeros(z.shape, int), np.full(z.shape, np.inf), np.zeros(z.shape)
        for dy, dx in AROUND:
            b = _shift(z, dy, dx, 0.0)
            m = b > 0
            s, n, lo, hi = s + b, n + m, np.where(m, np.minimum(lo, b), lo), np.maximum(hi, b)
        new = (z <= 0) & may & ~blocked & (n >= least) & (np.where(n > 0, hi - lo, 0) < 2 * JUMP * hi)
        z = np.where(new, s / np.maximum(n, 1), z)
    return z


def _groups(z):
    """Numbers of the groups of cells that hang together in the picture and in depth; gaps two cells wide are crossed, for the leaves of a bush."""
    import cv2
    h, w = z.shape
    none = np.float32(-50)
    g = np.where(z > 0, np.log(np.maximum(z, 1e-6)), none).astype(np.float32)
    for _ in range(2):
        g = np.where(g > -49, g, np.max([_shift(g, dy, dx, none) for dy, dx in AROUND], axis=0))
    out, mask, n = np.zeros((h, w), int), np.zeros((h + 2, w + 2), np.uint8), 0
    for j, i in np.argwhere(z > 0):
        if mask[j + 1, i + 1]:
            continue
        n += 1
        _, _, _, (x0, y0, ww, hh) = cv2.floodFill(g, mask, (int(i), int(j)), 0, APART, APART, 8 | (2 << 8) | cv2.FLOODFILL_MASK_ONLY)
        part = mask[y0 + 1:y0 + hh + 1, x0 + 1:x0 + ww + 1]
        out[y0:y0 + hh, x0:x0 + ww][part == 2] = n
        part[part == 2] = 1
    return np.where(z > 0, out, 0)


def _fitted(w, ok, cells, tau, ridge):
    """A small plane through the neighbours at each cell that belong to the same surface (1 / depth is flat on a flat surface): its middle. With few neighbours, as on
    a thin leaf, the plane is held upright to the light rather than tilted by chance."""
    a, r, far = np.zeros((6,) + w.shape), np.zeros((3,) + w.shape), 0.6 * len(cells) * max(max(abs(p[0]) for p in cells) ** 2 / (len(cells) / 4), 1.0)
    for dy, dx in cells:
        b, m = _shift(w, dy, dx, 0.0), _shift(ok, dy, dx, False)
        d = np.where(m, b - w, 0.0)
        k = np.where(m, np.exp(-(d / (tau * w)) ** 2) * np.exp(-(dx * dx + dy * dy) / far), 0.0)
        for q, v in enumerate((k, k * dx, k * dy, k * dx * dx, k * dx * dy, k * dy * dy)):
            a[q] += v
        for q, v in enumerate((k * d, k * dx * d, k * dy * d)):
            r[q] += v
    n, sx, sy, xx, xy, yy = a
    n = np.maximum(n, 1e-9)
    A, B, C = xx + ridge - sx * sx / n, xy - sx * sy / n, yy + ridge - sy * sy / n
    D = np.maximum(A * C - B * B, 1e-12)
    p, q = r[1] - sx * r[0] / n, r[2] - sy * r[0] / n
    gx, gy = (C * p - B * q) / D, (A * q - B * p) / D
    return np.where(ok, w + (r[0] - gx * sx - gy * sy) / n, w)


def carried_on(v, ok):
    """v everywhere: outside `ok` it goes on from what is nearest, ever more smoothly."""
    import cv2
    src, have = np.where(ok, v, 0.0).astype(np.float32), ok.astype(np.float32)
    out, done = src.copy(), ok.copy()
    for s in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0):
        n = cv2.GaussianBlur(have, (0, 0), s)
        m = ~done & (n > 0.02)
        out = np.where(m, cv2.GaussianBlur(src, (0, 0), s) / np.maximum(n, 1e-9), out)
        done |= m
    return np.where(done, out, float(np.median(v[ok])) if ok.any() else 1.0).astype(np.float32)


# ------------------------------------------------------------------ the whole

def _places(shape, step):
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    return np.stack([(x + 0.5) * step, (y + 0.5) * step], -1)


def _walls(r, z, step):
    """(cells that lie on a large flat wall, share of them): the ground, a house, a fence; a trunk is too round to count."""
    out = np.zeros(z.shape, bool)
    try:
        parts = R.flats(r)
    except (ValueError, np.linalg.LinAlgError):
        return out
    X = r["projector"].rays(_places(z.shape, step)) * z[..., None]
    for p in parts:
        if p["rough"] <= FLAT_ROUGH:
            on = (z > 0) & (np.abs((X - p["at"]) @ p["normal"]) < 0.012 * np.linalg.norm(p["at"]))
            if on.mean() >= FLAT_LEAST:
                out |= on
    return out


def _solid(z):
    """Without the crumbs: where only single spots were measured here and there (far off to the side, on something dark) the depth is not to be trusted."""
    import cv2
    m = (z > 0).astype(np.uint8)
    core = np.zeros_like(m)
    for a in ((0, 0), (0, 1), (1, 0), (1, 1)):                         # cells that belong to some full square of four
        core |= cv2.dilate(cv2.erode(m, np.ones((2, 2), np.uint8), anchor=a, borderValue=1), np.ones((2, 2), np.uint8), anchor=(1 - a[0], 1 - a[1]))
    # and where neighbours jump to and fro at random: a slope is even and a leaf is smooth, however many leaves there are
    rough, asked = np.zeros(z.shape, np.float32), np.zeros(z.shape, np.float32)
    for dy, dx in ((0, 1), (1, 0)):
        a, b = _shift(z, -dy, -dx, 0.0), _shift(z, dy, dx, 0.0)
        k = (z > 0) & (a > 0) & (b > 0)
        asked, rough = asked + k, rough + (k & (np.abs(a - 2 * z + b) > 0.008 * z))
    wild = cv2.blur(rough, (9, 9)) > 0.45 * np.maximum(cv2.blur(asked, (9, 9)), 0.15)
    return np.where(core.astype(bool) & (cv2.blur(core.astype(np.float32), (7, 7)) > 0.22) & ~wild & (m > 0), z, 0.0)


def _gaps(z, other, reach):
    """Cells without an answer that have the thing on both sides, closer than twice `reach` cells, and through which nothing else was seen."""
    import cv2
    n = max(int(round(reach)), 1)
    m = np.pad((z > 0).astype(np.uint8), n + 1)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))
    return (cv2.morphologyEx(m, cv2.MORPH_CLOSE, disc)[n + 1:-n - 1, n + 1:-n - 1] > 0) & (z <= 0) & ~other


def _holes(z, other):
    """Small holes wholly inside one surface, through which nothing else was seen."""
    import cv2
    rows, cols = z.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats((z <= 0).astype(np.uint8), connectivity=4)
    out = np.zeros(z.shape, bool)
    for k in range(1, n):
        x0, y0, w, h, area = stats[k]
        if area > max(0.002 * z.size, 30) or x0 == 0 or y0 == 0 or x0 + w >= cols or y0 + h >= rows:
            continue
        s = np.s_[y0 - 1:y0 + h + 1, x0 - 1:x0 + w + 1]
        hole = lab[s] == k
        ring = z[s][(cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~hole]
        if not other[s][hole].any() and np.ptp(ring) < 0.06 * np.median(ring):
            out[s] |= hole
    return out


def faint(r, cam, off, v):
    """Dark or shiny parts: each photo pixel there is too noisy to be trusted by itself, but its neighbours together are not. dict(X, px) of spots whose answer lies on the line
    it must lie on (projector and webcam are two eyes) and whose distance most of the neighbours share; the distance is their middle one, so it is rough."""
    if not {"white", "black", "sigma"} <= set(v):
        return None
    P, ok = r["projector"], v["ok"]
    known = ok & (v["sigma"] < 2)
    ys, xs = np.nonzero(known | (v["sigma"] < 8) & (v["white"] - v["black"] >= 8))
    at = np.stack([xs + 0.5, ys + 0.5], 1)
    d, ray = P.rays(np.stack([v["px"][ys, xs], v["py"][ys, xs]], 1).astype(float)), cam.rays(at)
    a, b = np.cross(ray, d), np.cross(ray, np.broadcast_to(cam.at, ray.shape))
    near = (a * b).sum(1) / np.maximum((b * b).sum(1), 1e-12)
    good = near > 1e-3
    X = d / np.where(good, near, 1.0)[:, None]
    good &= np.linalg.norm(cam.pixel(X) - at, axis=1) < max(2.0, 4 * off)
    # how far along the webcam's own ray: that is what neighbours share
    t = np.where(good, ((X - cam.at) * ray).sum(1) / (ray ** 2).sum(1), 0.0)
    good &= t > 0
    far = np.zeros((ok.shape[0] + 6, ok.shape[1] + 6), np.float32)
    far[ys[good] + 3, xs[good] + 3] = t[good]
    k = good & ~ok[ys, xs]
    if k.sum() < 50:
        return None
    ys, xs, ray = ys[k], xs[k], ray[k]
    w = np.stack([far[ys + 3 + dy, xs + 3 + dx] for dy, dx in _square(3)], 1)
    w[w == 0] = np.nan
    n = np.isfinite(w).sum(1)
    keep = n >= 14
    ys, xs, ray, w, n = ys[keep], xs[keep], ray[keep], w[keep], n[keep]
    if not len(ys):
        return None
    mid = np.nanmedian(w, 1)
    same = np.nansum(np.abs(w - mid[:, None]) < 0.04 * mid[:, None], 1) >= 0.6 * n
    X = cam.at + ray[same] * mid[same, None]
    p = P.pixel(X)
    on = (X[:, 2] > 0) & (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < P.size[0]) & (p[:, 1] < P.size[1])
    return dict(X=X[on], px=p[on]) if on.any() else None


def build(r, views, walls=False, only=None, step=None, gap=GAP):
    """The form from scans whose lenses are known (`lenses`). walls: keep large flat walls and the ground too. only: numbers of the pieces to keep. gap: how wide
    a gap is filled roughly, in parts of the picture's width; 0: none."""
    import cv2
    P, step = r["projector"], step or _step(views)
    cols, rows = int(np.ceil(P.size[0] / step)), int(np.ceil(P.size[1] / step))
    n, shape = rows * cols, (rows, cols)
    cell = lambda px, py: np.clip(py / step, 0, rows - 1).astype(int) * cols + np.clip(px / step, 0, cols - 1).astype(int)
    c = R.cloud(r, views)
    for k, v in enumerate(views):
        d = faint(r, r["cameras"][k], r["off"][k], v)
        if d is not None:                                               # only where nothing better was measured
            sure = np.bincount(cell(*c["px"][c["view"] == k].T), minlength=n) > 0
            m = ~sure[cell(*d["px"].T)]
            c = dict(X=np.concatenate([c["X"], d["X"][m]]), px=np.concatenate([c["px"], d["px"][m]]), view=np.concatenate([c["view"], np.full(m.sum(), k, np.uint8)]))
    i = cell(c["px"][:, 0], c["px"][:, 1])
    z, best, loose, both, off = np.zeros(n), np.zeros(n, int), np.zeros(n, bool), 0, 0
    for k, v in enumerate(views):
        m = c["view"] == k
        a, many = _medians(c["X"][m, 2].astype(float), i[m], n)
        a = np.where(_agree(a.reshape(shape)) >= 3, a.reshape(shape), 0.0).ravel()      # a spot by itself in mid air is a mistake
        many = np.where(a > 0, many, 0)
        two = (many > 0) & (best > 0)
        far = two & (np.abs(a - z) > JUMP * np.maximum(z, 1e-9))
        both, off, loose, near = both + int(two.sum()), off + int(far.sum()), loose | far, two & ~far
        z = np.where(near, (a * many + z * best) / np.maximum(many + best, 1), np.where(many > best, a, z))
        best = np.where(near, many + best, np.maximum(many, best))
        if v.get("moved") is not None:                                  # what one scan itself saw moving (stage.rig.quick)
            m = v["moved"] & v["ok"]
            loose |= np.bincount(cell(v["px"][m], v["py"][m]), minlength=n) > 0
    z, loose = _solid(z.reshape(shape)), loose.reshape(shape)
    if (z > 0).sum() < LEAST:
        raise R.TooLittle("Hardly anything was measured. Is the thing lit, in the webcam's view, and light enough to throw the projector's light back?")
    seen, left_out = z > 0, 0.0
    if not walls:
        flat = _walls(r, z, step)
        if flat.any() and (seen & ~flat).mean() >= REST:
            left_out, z = float(flat.mean()), np.where(flat, 0.0, z)
    pieces = _groups(z)
    many = np.bincount(pieces.ravel())
    many[0] = 0
    order = [k for k in np.argsort(-many) if many[k] >= LEAST]
    if not order:
        raise R.TooLittle("Only scattered spots were measured, nothing that hangs together. Longer exposure, or a lighter surface.")
    number = np.zeros(len(many), int)
    number[order] = np.arange(1, len(order) + 1)
    pieces = number[pieces]
    kept = np.isin(pieces, list(only)) if only else pieces > 0
    if not kept.any():
        raise ValueError(f"there is no piece {', '.join(map(str, only))}: this scan has 1 to {len(order)}")
    other = seen & ~kept
    z = _closed(np.where(kept, z, 0.0), other)
    near = cv2.dilate(other.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    filled = _holes(z, other) | (_gaps(z, near, gap * cols) if gap else False)
    m = (z > 0) | filled
    z = np.where(z > 0, z, carried_on(z, z > 0))
    unit = float(np.median(z[m]))
    z = z / unit
    w = np.where(m, 1 / np.maximum(z, 1e-6), 1.0)
    fine = np.clip(_fitted(_fitted(w, m, _square(2), 0.02, 0.6), m, _square(2), 0.012, 0.6), 0.2, 5)
    broad = np.clip(_fitted(_fitted(fine, m, _square(3, 2), 0.05, 0.6), m, _square(3, 2), 0.05, 0.6), 0.2, 5)
    # the edge: just inside what was measured, and wide where things moved
    hard = np.clip(2.2 * cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8) - 1.0, 0, 1)
    soft = np.clip(1.6 * cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3.0) - 0.5, 0, 1)
    shaky = np.clip(3 * cv2.GaussianBlur(loose.astype(np.float32), (0, 0), 2.5), 0, 1)
    here = np.where(m, hard * (1 - shaky) + soft * shaky, 0.0).astype(np.float32)
    X = P.rays(_places(shape, step)) * (z * unit)[..., None]
    share = lambda a: float((a & m).sum() / max(m.sum(), 1))
    rep = dict(share=float(m.mean()), filled=share(filled), loose=share(loose), walls=left_out, pieces=len(order), kept=[int(v) for v in np.unique(pieces[kept])],
               doubt=float(np.median(R.depth_doubt(r, X[m][::7]))), off=[round(v, 3) for v in r["off"]], apart=round(float(r["apart"]), 1), angle=[round(v, 1) for v in r["angle"]],
               disagree=off / both if both else None, known=bool(r.get("known")), views=len(views), relief=float(np.ptp(np.percentile(z[m], [5, 95]))), step=step,
               each=[dict(number=k, share=float((pieces == k).mean()), far=float(np.median(z[pieces == k]))) for k in range(1, min(len(order), 12) + 1)])
    rep["no"] = refused(rep)
    rep["words"] = words(rep)
    return Form(carried_on(1 / fine, m), carried_on(1 / broad, m), here, P.focal, tuple(P.centre), tuple(P.size), step, pieces, rep)


def refused(r):
    """Why this form must not go on the wall; empty when it may."""
    say = []
    if max(r["off"]) > 1.2:
        say.append(f"the scans do not fit together ({max(r['off']):.1f} photo pixels off). Something moved between them, or the lenses are not those of this projector and webcam: scan again.")
    if (r["disagree"] or 0) > 0.35:
        say.append(f"the scans disagree in {r['disagree']:.0%} of what both saw. Something moved between them: scan again.")
    return say


def words(r):
    """What was measured and how far to trust it, honest first."""
    kept = ", ".join(map(str, r["kept"][:12])) + (" ..." if len(r["kept"]) > 12 else "")
    say = [f"Something stands in {r['share']:.0%} of the picture. Pieces found: {r['pieces']}; used: {kept}."]
    if r["walls"]:
        say.append(f"Left out: a flat wall or the ground, {r['walls']:.0%} of the picture (--walls keeps it).")
    say.append(f"Distances are good to about {max(r['doubt'], 1e-3):.1%} from spot to spot; from front to back the thing takes {r['relief']:.0%} of its distance."
               + ("" if r["relief"] > 4 * r["doubt"] else " That is close to the error: put the webcam further to the side."))
    worst = max(r["off"])
    say.append(f"The scans fit together to {worst:.2f} photo pixels: " + ("good." if worst < 0.6 else "usable." if worst < 1.2 else
               "POOR. Something moved, or the lenses are not those of this projector and webcam. Do not trust the form."))
    if r["known"]:
        say.append("The lenses come from an earlier measurement" + ("; one scan cannot check them. The whole may be a little too deep or too flat; edges and bumps are right." if r["views"] == 1 else "."))
    if r["disagree"] is not None and r["disagree"] > 0.05:
        say.append(f"The scans disagree in {r['disagree']:.0%} of what both saw: wind, or something was moved. Edges there are soft.")
    elif r["loose"] > 0.03:
        say.append(f"{r['loose']:.0%} of it moved during the scan: its edges are soft.")
    if r["filled"] > 0.10:
        say.append(f"{r['filled']:.0%} was filled in roughly from its surroundings (between leaves, on dark or wet spots).")
    return say


def picture(f):
    """RGB, for a person: near bright, far dark, a colour for each piece, with its number; pieces not used are dim."""
    import cv2
    h, w = f.z.shape
    m = f.here > 0
    lo, hi = np.percentile(f.z[m], [2, 98])
    gy, gx = np.gradient(f.z / np.maximum(f.broad, 1e-6))
    k = np.clip((1.0 - 0.7 * np.clip((f.z - lo) / max(hi - lo, 1e-6), 0, 1)) * (1 + 60 * (gx + gy)), 0.1, 1.0)
    tint = np.array([[1, .8, .5], [.5, .9, 1], [.7, 1, .5], [1, .6, .8], [.8, .7, 1], [1, 1, .5]])
    out = tint[f.pieces % len(tint)] * np.where(m, k * f.here, np.where(f.pieces > 0, 0.12, 0))[..., None]
    out = np.ascontiguousarray(cv2.resize((np.clip(out, 0, 1) * 255).astype(np.uint8), (w * 3, h * 3), interpolation=cv2.INTER_NEAREST))
    for n in range(1, min(int(f.pieces.max()), 12) + 1):
        ys, xs = np.nonzero(f.pieces == n)
        at = (int(np.median(xs)) * 3 - 8, int(np.median(ys)) * 3 + 8)
        for colour, thick in (((0, 0, 0), 6), ((255, 255, 255), 2)):
            cv2.putText(out, str(n), at, cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, thick, cv2.LINE_AA)
    return out


def save(f, path):
    """One small file. It holds the shape of a real place: private, like the scans."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.npz")
    np.savez_compressed(tmp, version=VERSION, z=f.z, broad=f.broad, here=np.rint(f.here * 255).astype(np.uint8), focal=f.focal, centre=np.array(f.centre, float),
                        size=np.array(f.size, np.int32), step=f.step, pieces=f.pieces.astype(np.int16), report=json.dumps(f.report))
    tmp.replace(path)
