"""A whole room as one distance per projector pixel, for illusions on it (stage.mapping.illusions): walls, cloth, plants and all.

stage.rig.form builds the form of a thing. A room is harder: it reaches from near leaves to the back wall, and lenses that fit the wall to a pixel may still place a leaf a few percent off, for each
webcam place differently. Mixed cell by cell that looks like noise. So here the places are first brought into agreement with each other, and then blended softly, so that no seam shows where one of them
ends.

    s = build(r, views)        dict(z, here, light, off): z in the lenses' unit
    save(s, r, path)           the file stage.mapping.forms.load reads, and `light` besides: how strongly each spot gives the projector's light back"""
import json

import numpy as np

from . import form as FO, roomfit as R

SAME = 0.05                    # share of the distance: places further apart than this at one cell saw two different things
CLOSE = 0.010                  # after agreement: a place further off than this is left out at that cell
FAR = 64                       # projector px: how far from an outline `rim` counts
SOFT = 14                      # cells over which a place fades in from the border of what it saw


def _basis(x, y, w):
    """What a wrong lens may do to one over the distance: a little stretch and shift that change smoothly across the picture."""
    one = np.ones_like(w)
    return np.stack([one, x, y, x * y, x * x, y * y, w, w * x, w * y, w * x * y, w * x * x, w * y * y, w * w], -1)


def agreed(z, rounds=12, say=None):
    """z: (places, rows, cols), 0 where nothing was seen. Gives them corrected so that they agree where they saw the same, and how far apart they were before and after (share of the distance, median)."""
    z = np.asarray(z, float)
    n, rows, cols = z.shape
    y, x = np.meshgrid(np.linspace(-1, 1, rows), np.linspace(-1, 1, cols), indexing="ij")
    w = np.where(z > 0, 1 / np.maximum(z, 1e-9), 0.0)
    unit = np.median(w[w > 0])
    w = w / unit
    now = w.copy()
    see = w > 0

    def middle(a):
        many = see.sum(0)
        s = np.sort(np.where(see, a, np.inf), axis=0)
        i, j = np.maximum((many - 1) // 2, 0), np.minimum(many // 2, n - 1)
        got = 0.5 * (np.take_along_axis(s, i[None], 0)[0] + np.take_along_axis(s, j[None], 0)[0])
        return np.where(many > 0, got, 0.0), many

    def apart(a):
        mid, many = middle(a)
        d = [np.abs(a[k] - mid)[see[k] & (many > 1)] / mid[see[k] & (many > 1)] for k in range(n)]
        d = np.concatenate(d) if d else np.zeros(0)
        return float(np.median(d[d < SAME])) if (d < SAME).any() else 0.0
    before = apart(now)
    B = [_basis(x[see[k]], y[see[k]], w[k][see[k]]) for k in range(n)]
    for q in range(rounds):
        mid, many = middle(now)
        tight = max(SAME * 0.75 ** q, 0.006)
        for k in range(n):
            m, a = many[see[k]] > 1, now[k][see[k]]
            goal = mid[see[k]]
            e = np.abs(a - goal) / np.maximum(goal, 1e-9)
            weight = np.where(m, 1 / (1 + (e / tight) ** 2) ** 2, 0.0) + 1e-6
            near = 1 + 6 * np.clip((goal - 1.12) / 0.3, 0, 1)                 # there are few near things and much wall: they count more
            ww = weight * near
            A = (B[k] * ww[:, None]).T @ B[k] + 1e-3 * len(ww) * np.diag([1e-4] * 6 + [1e-4] * 7) * ww.mean()
            c = np.linalg.solve(A, (B[k] * ww[:, None]).T @ goal)
            now[k][see[k]] = B[k] @ c
    if say:
        say(f"the places disagreed by {before:.2%} of the distance, now by {apart(now):.2%}")
    out = np.where(see & (now > 0.05), 1 / np.maximum(now * unit, 1e-9), 0.0)
    return out, before, apart(now)


def blended(z, sure=None):
    """One distance a cell from places that agree. Each place fades in from the border of what it saw; one that saw something else there is left out. (z, how many agree)"""
    import cv2
    z = np.asarray(z, float)
    n = len(z)
    see = z > 0
    order = np.sort(np.where(see, z, np.inf), axis=0)
    many = see.sum(0)
    # what most places saw; between two answers the one with more support round it
    best, votes = np.zeros(z.shape[1:]), np.zeros(z.shape[1:])
    for k in range(n):
        near = sum((np.abs(z[j] - z[k]) < CLOSE * np.maximum(z[k], 1e-9)) & see[j] for j in range(n))
        support = np.where(see[k], near + 0.5 * cv2.blur(see[k].astype(np.float32), (9, 9)), 0.0)
        take = support > votes
        best, votes = np.where(take, z[k], best), np.where(take, support, votes)
    sums, weights, agree = np.zeros_like(best), np.zeros_like(best), np.zeros(best.shape, int)
    for k in range(n):
        same = see[k] & (np.abs(z[k] - best) < CLOSE * np.maximum(best, 1e-9))
        soft = np.clip(cv2.distanceTransform(np.pad(same.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1] / SOFT, 0, 1) ** 2 + 1e-3
        w = np.where(same, soft * (sure[k] if sure is not None else 1.0), 0.0)
        sums, weights, agree = sums + w * z[k], weights + w, agree + same
    del order, many
    return np.where(weights > 0, sums / np.maximum(weights, 1e-12), 0.0), agree


def smooth(z, m, rounds=2, reach=2, bend=0.006):
    """Less noise, edges untouched: every cell on the slanted plane through its neighbours of the same surface."""
    w = np.where(m, 1 / np.maximum(z, 1e-6), 1.0)
    for q in range(rounds):
        w = FO._fitted(w, m, FO._square(reach), bend * (1.0 if q else 1.6), 0.6)
    return np.where(m, 1 / np.maximum(w, 1e-6), 0.0)


def flowed(z, colour, known, far=40, most=1.6):
    """Cells without a distance take that of the measured cell which is reached with the least change of colour: a thin green stem before a white wall goes on from the green end that was measured.
    known: whether the colour itself was seen. (z, cells filled)"""
    import heapq
    rows, cols = z.shape
    c = np.sqrt(np.clip(colour, 0, 1)).astype(np.float32)
    grey = c.mean(-1, keepdims=True)
    c = np.concatenate([1.6 * grey, 4.0 * (c - grey)], -1)                    # tint says more than brightness: a leaf is dark here and light there
    out, cost, way = z.copy(), np.where(z > 0, 0.0, np.inf), np.zeros(z.shape, np.int32)
    src = np.where((z > 0), np.arange(rows * cols).reshape(rows, cols), -1)
    hole = z <= 0
    edge = (z > 0) & (FO._shift(hole, 0, 1, False) | FO._shift(hole, 0, -1, False) | FO._shift(hole, 1, 0, False) | FO._shift(hole, -1, 0, False))
    heap = [(0.0, int(y), int(x)) for y, x in zip(*np.nonzero(edge))]
    heapq.heapify(heap)
    C, flat = c.reshape(-1, c.shape[-1]), out.ravel()
    while heap:
        k, y, x = heapq.heappop(heap)
        if k > cost[y, x]:
            continue
        s = src[y, x]
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            v, u = y + dy, x + dx
            if 0 <= v < rows and 0 <= u < cols and z[v, u] <= 0 and way[y, x] < far:
                step = float(np.abs(c[v, u] - C[s]).sum()) + 0.012 + (0.0 if known[v, u] else 0.03)
                if k + step < cost[v, u] and k + step < most:
                    cost[v, u], src[v, u], way[v, u] = k + step, s, way[y, x] + 1
                    heapq.heappush(heap, (k + step, v, u))
    got = hole & (src >= 0)
    out[got] = flat[src[got]]
    return out, got


def outlined(s, things, size):
    """The scan knows the outline of a leaf to a cell; the map's cut-outs know it to a pixel or two, and thin stems whole. things: for each its rings in projector px (holes included). Inside them the
    measured depth of what stands in front goes on to every cell; just outside, nothing of it is left. Adds `rim`: px to the nearest outline, above 0 inside, at most FAR."""
    import cv2
    w, h = size
    z, step = s["z"].copy(), s["step"]
    rows, cols = z.shape
    whole = np.zeros((h, w), np.uint8)
    for rings in things:
        one = np.zeros((h, w), np.uint8)
        cv2.fillPoly(one, [np.round(np.asarray(r, float) * 16).astype(np.int32) for r in rings], 255, cv2.LINE_8, 4)       # rings within rings are holes
        whole = np.maximum(whole, one)
    rim = np.clip(cv2.distanceTransform(whole, cv2.DIST_L2, 5) - cv2.distanceTransform(255 - whole, cv2.DIST_L2, 5), -FAR, FAR).astype(np.float32)
    share = cv2.resize(whole, (cols, rows), interpolation=cv2.INTER_AREA)
    inside = share > 127
    wide = cv2.dilate(whole, np.ones((2 * 5 * step + 1,) * 2, np.uint8))
    around = cv2.resize(wide, (cols, rows), interpolation=cv2.INTER_NEAREST) > 0
    m = s["here"] > 0.5
    behind = FO.carried_on(np.where(m & ~around, z, 0.0), m & ~around)
    front = inside & m & (z < behind * (1 - 0.02))
    n, lab = cv2.connectedComponents(inside.astype(np.uint8), connectivity=8)
    v = np.where(front, 1 / np.maximum(z, 1e-6), 0.0)
    good = np.zeros(z.shape, bool)
    for k in range(1, n):
        a = lab == k
        if (a & front).sum() < 12:
            continue
        ys, xs = np.nonzero(a)
        box = np.s_[max(ys.min() - 1, 0):ys.max() + 2, max(xs.min() - 1, 0):xs.max() + 2]
        A, F, V = a[box], (front & a)[box], v[box].copy()
        V = _inside(V, F, A)
        v[box] = np.where(A, V, v[box])
        good |= a
    z = np.where(good, 1 / np.maximum(v, 1e-6), z)
    over = around & ~inside & (z < behind * (1 - 0.015)) & (cv2.dilate(good.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)       # what the scan smeared over the outline
    z = np.where(over, behind, z)
    here = np.where(good, 1.0, s["here"]).astype(np.float32)
    here = np.where(over, 1.0, here)
    return dict(s, z=z, here=here, rim=rim)


def mapped(path, size):
    """The things of a saved map, for `outlined`: Stage's mapping.json (its first output), or a list of surfaces as `rig` writes it. ValueError when it is neither."""
    from ..mapping import outputs as O, surfaces as S
    from ..mapping.nearfield import outline
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw = raw["outputs"][0] if isinstance(raw, dict) and raw.get("outputs") else raw
        sset = O.Output.from_dict(raw).set if "size" in raw else S.SurfaceSet.from_dict(raw, output=tuple(size))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as ex:
        raise ValueError(f"{path.name} is not a map: {type(ex).__name__}: {ex}") from None
    k = np.array([size[0] / sset.output[0], size[1] / sset.output[1]])
    out = [[np.asarray(r, float) * k for r in outline(sset, s) if len(r) >= 3] for s in sset.enabled() if s.get("role") == "object"]
    return [r for r in out if r]


def _inside(v, known, where, rounds=400):
    """Values spread from the known cells through a shape, smooth between them, never through the air outside it."""
    a = np.where(known, v, 0.0)
    w = known.astype(float)
    for _ in range(4 * max(v.shape)):                                          # reach every cell first
        if (w[where] > 0).all():
            break
        s, k = 0.0, 0.0
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            s, k = s + FO._shift(a, dy, dx, 0.0) * (FO._shift(w, dy, dx, 0.0) > 0), k + (FO._shift(w, dy, dx, 0.0) > 0)
        new = where & (w <= 0) & (k > 0)
        if not new.any():
            break
        a, w = np.where(new, s / np.maximum(k, 1), a), np.where(new, 1.0, w)
    ok = where & (w > 0)
    for _ in range(rounds):                                                    # then even out between the known ones
        s, k = 0.0, 0.0
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            q = FO._shift(ok, dy, dx, False)
            s, k = s + np.where(q, FO._shift(a, dy, dx, 0.0), 0.0), k + q
        a = np.where(ok & ~known & (k > 0), s / np.maximum(k, 1), a)
    return a


def build(r, views, step=2, say=lambda text: None):
    """The room from scans whose lenses are known (stage.rig.form.lenses)."""
    import cv2
    P = r["projector"]
    cols, rows = int(np.ceil(P.size[0] / step)), int(np.ceil(P.size[1] / step))
    n, shape = rows * cols, (rows, cols)
    c = R.cloud(r, views)
    i = np.clip(c["px"][:, 1] / step, 0, rows - 1).astype(int) * cols + np.clip(c["px"][:, 0] / step, 0, cols - 1).astype(int)
    each, light = [], []
    for k in range(len(views)):
        m = c["view"] == k
        a, _ = FO._medians(c["X"][m, 2].astype(float), i[m], n)
        a = np.where(FO._agree(a.reshape(shape)) >= 3, a.reshape(shape), 0.0)
        each.append(a)
        many = np.maximum(np.bincount(i[m], minlength=n), 1)
        light.append(np.stack([np.bincount(i[m], ((c["color"][m, q] / 255.0) ** 2.2), minlength=n) / many for q in range(3)], -1).reshape(rows, cols, 3) * (a > 0)[..., None])
    each = np.array(each)
    each, before, after = agreed(each, say=say)
    z, agree = blended(each)
    z = FO._solid(z)
    seen = z > 0
    pieces = FO._groups(z)
    many = np.bincount(pieces.ravel())
    many[0] = 0
    z = np.where(many[pieces] >= 24, z, 0.0)                               # crumbs
    nothing = np.zeros(shape, bool)
    z = FO._closed(z, nothing)
    m = (z > 0) | FO._holes(z, nothing)
    z = np.where(z > 0, z, FO.carried_on(z, z > 0))
    z = np.where(m, smooth(z, m), FO.carried_on(np.where(m, z, 0.0), m))
    here = np.clip(2.2 * cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8) - 0.9, 0, 1) * m
    # how each spot gives light back: the middle of what the places saw, as strong as a white wall in the same light would be 1
    lit = np.array(light)
    lit = np.where(lit.sum(-1, keepdims=True) > 0, lit, np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for k in range(len(lit)):
                lit[k] /= np.nanpercentile(lit[k].mean(-1), 90)
            col = np.nanmedian(lit, axis=0)
    known = np.isfinite(col).all(-1)
    col = np.nan_to_num(np.clip(col, 0, 1.5) / 1.5)
    hole = (col.sum(-1) <= 0).astype(np.uint8)
    col = cv2.inpaint((col * 255).astype(np.uint8), hole, 3, cv2.INPAINT_TELEA).astype(np.float32) / 255 if hole.any() and not hole.all() else col.astype(np.float32)
    z, got = flowed(np.where(m, z, 0.0), col, known)
    m = cv2.medianBlur((z > 0).astype(np.uint8), 5) > 0                      # no frayed borders
    z = np.where(m & (z <= 0), FO.carried_on(z, z > 0), z)
    full = np.where(m, z, FO.carried_on(np.where(m, z, 0.0), m & (z > 0)))
    z = np.where(got & m, smooth(full, m, 1), full)
    here = np.clip(2.2 * cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8) - 0.9, 0, 1) * m
    return dict(z=z, here=here.astype(np.float32), light=col, pieces=FO._groups(np.where(m, z, 0.0)), before=before, after=after, seen=float(seen.mean()), agree=agree, step=step, best=int(np.argmax([v["ok"].sum() for v in views])))


def save(s, r, path, seat=None):
    """The room's shape: private, like the scans. seat: number of the place one watches from, 1 the first; as a rule the one that saw the most."""
    P, m = r["projector"], s["here"] > 0
    unit = float(np.median(s["z"][m]))
    z = (s["z"] / unit).astype(np.float32)
    words = [f"The places disagreed by {s['before']:.2%} of the distance before they were brought together, and by {s['after']:.2%} after.", f"{s['seen']:.0%} of the picture was measured."]
    seat = s["best"] if seat is None else seat - 1
    try:
        flat = [p for p in R.flats(r) if p["rough"] < 0.0005]
    except (ValueError, KeyError, np.linalg.LinAlgError):
        flat = []
    walls = np.array([[*p["normal"], *(np.asarray(p["at"]) / unit)] for p in flat], float).reshape(-1, 6)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.npz")
    np.savez_compressed(tmp, version=FO.VERSION, z=z, broad=z, here=np.rint(s["here"] * 255).astype(np.uint8), focal=P.focal, centre=np.array(P.centre, float), size=np.array(P.size, np.int32),
                        step=s["step"], pieces=np.minimum(s["pieces"], 32000).astype(np.int16), light=np.rint(s["light"] * 255).astype(np.uint8), unit=unit, seat=np.asarray(r["cameras"][seat].at, float) / unit, walls=walls, **(dict(rim=np.rint(s["rim"] * 100).astype(np.int16)) if "rim" in s else {}), report=json.dumps(dict(words=words)))
    tmp.replace(path)
    return unit
