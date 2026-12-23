"""The flat parts of a room, found on the projector's own pixels from one or several views at once.

A camera sees a flat surface through one perspective, however many leaves, stems and shadows cut it into pieces. So the pieces belong
together when one perspective per view fits them all, and two camera positions vote on the same projector pixels: what one of them does
not see, the other may. Nothing about the cameras is needed, not even where they stand.

    g = gather(views, lenses)            the views on one grid of projector cells
    p = planes(g)                        [dict(cells, H: view -> 3x3 projector to photo, share, off)], biggest first
    t = joined(p, g)                     flats that go over into each other are one thing

stage.rig.silhouettes makes surfaces of them."""
import numpy as np

CELL = 8                       # projector px
TOL = 0.6                      # photo px a cell may lie beside its plane (two real scans were good to 0.15)
PATCH = 5                      # cells to each side in the patch a plane is guessed from
LEAST = 0.006                  # share of the seen cells: smaller ones are not worth a surface
MOST = 14
SHADE = 0.3                    # difference of the logarithms of two brightnesses: a third brighter is another material


def gather(views, lenses=None, cell=CELL):
    """dict(at: [view][rows, cols, 2] photo place, by: [rows, cols, 2] the projector place it belongs to, there: [view][rows, cols], size, cell)."""
    w, h = views[0]["size"]
    if any(tuple(v["size"]) != (w, h) for v in views):
        raise ValueError("the views were made at different projector resolutions")
    cols, rows = int(np.ceil(w / cell)), int(np.ceil(h / cell))
    at, by, there, shade = [], [], [], []
    for k, v in enumerate(views):
        ys, xs = np.nonzero(v["ok"])
        q = np.stack([xs + 0.5, ys + 0.5], 1).astype(float)
        if lenses is not None and lenses[k] is not None:
            q = lenses[k].undo(q)
        p = np.stack([v["px"][ys, xs], v["py"][ys, xs]], 1).astype(float)
        i = np.clip(p[:, 0] / cell, 0, cols - 1).astype(int) + cols * np.clip(p[:, 1] / cell, 0, rows - 1).astype(int)
        n = np.bincount(i, minlength=rows * cols)

        def mean(a):
            return np.bincount(i, a, rows * cols) / np.maximum(n, 1)
        mq, mp = np.stack([mean(q[:, 0]), mean(q[:, 1])], 1), np.stack([mean(p[:, 0]), mean(p[:, 1])], 1)
        wide = np.sqrt(mean(((q - mq[i]) ** 2).sum(1)))
        full = n >= 3
        usual = np.median(wide[full]) if full.any() else 1.0
        good = full & (wide < 2.5 * usual + 1.0)                      # an edge between near and far runs through the others
        at.append(mq.reshape(rows, cols, 2))
        by.append(mp.reshape(rows, cols, 2))
        there.append(good.reshape(rows, cols))
        shade.append(mean((v["white"] - v["black"])[ys, xs].astype(float)).reshape(rows, cols))
    return dict(at=at, by=by, there=there, shade=_one_shade(there, shade), size=(w, h), cell=cell)


def _one_shade(there, shade):
    """The logarithm of how bright each cell is under white light, as the first view has it, filled up from the others."""
    s = np.where(there[0], np.log(np.maximum(shade[0], 1.0)), np.nan)
    for t, b in zip(there[1:], shade[1:]):
        b = np.log(np.maximum(b, 1.0))
        both = t & np.isfinite(s)
        s = np.where(np.isfinite(s) | ~t, s, b + (np.median((s - b)[both]) if both.sum() > 20 else 0.0))
    return s


def _like(g, take, by):
    """The cells about as bright as the taken ones nearest to them: a cloth hung on a wall is another thing than the wall."""
    import cv2
    s = np.nan_to_num(g["shade"])
    a = cv2.GaussianBlur((s * take).astype(np.float32), (0, 0), by)
    n = cv2.GaussianBlur(take.astype(np.float32), (0, 0), by)
    return (n > 1e-6) & (np.abs(s - a / np.maximum(n, 1e-6)) < SHADE)


def _fit(p, q, robust=False):
    import cv2
    if len(p) < 8:
        return None
    return cv2.findHomography(p, q, cv2.RANSAC if robust else 0, TOL, maxIters=300)[0]


def _off(H, p, q):
    r = np.concatenate([p, np.ones(p.shape[:-1] + (1,))], -1) @ H.T
    with np.errstate(all="ignore"):
        d = np.linalg.norm(r[..., :2] / r[..., 2:] - q, axis=-1)
    return np.where(np.isfinite(d), d, 1e9)


def _residual(Hs, g):
    """How far each cell is from a plane: the worst of the views that see it and know the plane; inf where none does."""
    out = np.full(g["there"][0].shape, -1.0)
    for H, at, by, there in zip(Hs, g["at"], g["by"], g["there"]):
        if H is not None:
            out = np.where(there, np.maximum(out, _off(H, by, at)), out)
    return np.where(out < 0, np.inf, out)


def _refit(g, take, robust=False):
    return [_fit(by[take & there], at[take & there], robust) if (take & there).sum() >= 12 else None for at, by, there in zip(g["at"], g["by"], g["there"])]


def _grow(g, start, free, tol):
    """From a patch to the whole plane: fit, take what lies near it, fit again; each time a little further out."""
    import cv2
    take, reach = start, start
    Hs = _refit(g, start)
    for step in range(12):
        if all(H is None for H in Hs):
            return None, None
        k = 2 * int(4 * 1.6 ** min(step, 8)) + 1
        reach = cv2.dilate(take.astype(np.uint8), np.ones((min(k, 401), min(k, 401)), np.uint8)).astype(bool)
        new = reach & free & (_residual(Hs, g) < tol) & _like(g, take, min(2.0 + 2.0 * step, 12.0))
        if step > 4 and (new ^ take).sum() < 0.005 * max(take.sum(), 1):
            break
        take = new
        Hs = _refit(g, take)
    return Hs, take


def planes(g, tol=TOL, most=MOST, least=LEAST, tries=60, seed=0):
    """The flat parts, biggest first, and then every cell given to the one it fits best."""
    import cv2
    seen = np.any(g["there"], axis=0)
    free, rng, found = seen.copy(), np.random.default_rng(seed), []
    small = max(20, least * seen.sum())
    while len(found) < most and free.sum() > small:
        best = None
        inner = cv2.boxFilter(free.astype(np.float32), -1, (2 * PATCH + 1, 2 * PATCH + 1), normalize=True, borderType=cv2.BORDER_CONSTANT) * free
        ys, xs = np.nonzero(inner > 0.6)
        if len(ys) == 0:
            break
        for k in rng.choice(len(ys), min(tries, len(ys)), replace=False):
            patch = np.zeros_like(free)
            patch[max(ys[k] - PATCH, 0):ys[k] + PATCH + 1, max(xs[k] - PATCH, 0):xs[k] + PATCH + 1] = True
            patch &= free & (np.abs(g["shade"] - g["shade"][ys[k], xs[k]]) < SHADE)
            Hs = _refit(g, patch)
            r = _residual(Hs, g)[patch]
            if np.median(r) > 0.5 * tol:
                continue
            Hs, take = _grow(g, patch, free, tol)
            if Hs is not None and (best is None or take.sum() > best[1].sum()):
                best = (Hs, take)
        if best is None or best[1].sum() < small:
            break
        found.append(best)
        free &= ~cv2.dilate(best[1].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if not found:
        return []
    r = np.stack([_residual(Hs, g) + np.where(_like(g, take, 12.0) | take, 0.0, 4 * tol) for Hs, take in found])
    # neighbours decide together: the mean misfit of a small window, so single cells do not flip
    soft = np.stack([cv2.boxFilter(np.where(seen, np.minimum(k, 4 * tol), 0).astype(np.float32), -1, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT) for k in r])
    label = np.argmin(soft, 0)
    fits = seen & (np.take_along_axis(r, label[None], 0)[0] < 2 * tol)
    out = []
    for k, (Hs, _) in enumerate(found):
        m = fits & (label == k)
        if m.sum() < small:
            continue
        off = _residual(Hs, g)[m]
        out.append(dict(cells=m, H=Hs, share=float(m.sum() / m.size), off=float(np.median(off))))
    return sorted(out, key=lambda p: -p["share"])


def _by_material(p, g):
    """A flat part that lies on two materials (a strip of wall beside the cloth hung on it) as two, else as it is."""
    import cv2
    m = p["cells"]
    s = cv2.medianBlur(np.where(m, np.nan_to_num(g["shade"]), 0).astype(np.float32), 5)
    v = np.sort(s[m])
    n, edge = len(v), max(8, len(p["cells"][m]) // 25)
    if n < 4 * edge:
        return [p]
    i = np.arange(edge, n - edge)
    c, c2 = np.cumsum(v, dtype=float), np.cumsum(v.astype(float) ** 2)
    left = c2[i - 1] - c[i - 1] ** 2 / i
    right = (c2[-1] - c2[i - 1]) - (c[-1] - c[i - 1]) ** 2 / (n - i)
    k = i[int(np.argmin(left + right))]
    dark, light = float(np.median(v[:k])), float(np.median(v[k:]))
    if light - dark < SHADE or (left + right).min() > 0.35 * (c2[-1] - c[-1] ** 2 / n):       # one material, unevenly lit
        return [p]
    up = m & (s > (dark + light) / 2)
    return [dict(p, cells=x, share=float(x.mean())) for x in (up, m & ~up) if x.sum() >= edge]


def _border(a, b, by=2):
    """The cells of a and of b that lie along their common border, up to `by` cells away."""
    import cv2
    k = np.ones((2 * by + 1, 2 * by + 1), np.uint8)
    return a & cv2.dilate(b.astype(np.uint8), k).astype(bool), b & cv2.dilate(a.astype(np.uint8), k).astype(bool)


def joined(found, g, step=2.0, crease=9.0):
    """Things: neighbouring flat parts that go over into each other without a step, a crease or another colour are one thing that bulges a
    little (a cloth, an old wall). [dict(cells, H, share, off, parts)], biggest first."""
    found = [q for p in found for q in _by_material(p, g)]
    n, of = len(found), list(range(len(found)))
    for a in range(n):
        for b in range(a + 1, n):
            ea, eb = _border(found[a]["cells"], found[b]["cells"])
            if min(ea.sum(), eb.sum()) < 8:
                continue
            wa, wb = _border(found[a]["cells"], found[b]["cells"], 10)                # the cells right at a seam are a mixture of both
            shade = abs(np.median(g["shade"][wa]) - np.median(g["shade"][wb]))
            over = max(np.median(_residual(found[a]["H"], g)[eb]), np.median(_residual(found[b]["H"], g)[ea]))
            # carried on over the smaller one, a wall round a corner is soon tens of pixels off; a bulge is not
            far = min(np.percentile(_residual(found[a]["H"], g)[found[b]["cells"]], 75), np.percentile(_residual(found[b]["H"], g)[found[a]["cells"]], 75))
            if shade < SHADE and over < step and far < crease:
                x, y = of[a], of[b]
                of = [x if o == y else o for o in of]
    out = []
    for o in sorted(set(of)):
        parts = [p for p, q in zip(found, of) if q == o]
        cells = np.any([p["cells"] for p in parts], axis=0)
        H = parts[0]["H"] if len(parts) == 1 else [h if h is not None else k for h, k in zip(_refit(g, cells), parts[0]["H"])]
        off = _residual(H, g)[cells]
        out.append(dict(cells=cells, H=H, share=float(cells.mean()), off=float(np.median(off)), worst=float(np.percentile(off, 95)), parts=len(parts)))
    return sorted(out, key=lambda p: -p["share"])
