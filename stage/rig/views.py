"""Several looks at one projection: a webcam's scan, a scan from another place, phone photos of the marker pattern.

What they share is the projector's pixels, not a camera position. A view is a dict as `scan.scan` makes it (px, py, ok, sigma, white,
black, size: for each photo pixel the projector pixel that lights it), so a surface can be fitted in any of them.

    compare(a, b)        do two views show the same projection? For a projector pixel seen by both, the place in one photo leaves only a
                         line in the other (the epipolar line), whatever the room looks like. Bad decodes, a photo of another set-up, or a
                         projector that was moved break that.
    coverage(views)      what is seen by how many, and in words what is still missing"""
import numpy as np

CELL = 16                      # projector px: views are compared cell by cell
ENOUGH = 40                    # cells two views must share to be compared at all
NEAR = 3.0                     # px at 1280 px photo width: this near its line a place agrees
SAME, OTHER = 0.96, 0.5        # share of agreeing places: surely the same projection (real pairs reach 0.99), and surely not


def cells(view, cell=CELL):
    """(there [rows, cols], photo place of each cell [rows, cols, 2]): where a view sees each cell of the projector, the median of its
    pixels; cells whose pixels lie far apart in the photo (an edge between near and far) are left out."""
    w, h = view["size"]
    cols, rows = int(np.ceil(w / cell)), int(np.ceil(h / cell))
    ys, xs = np.nonzero(view["ok"])
    i = np.clip(view["px"][ys, xs] / cell, 0, cols - 1).astype(int)
    j = np.clip(view["py"][ys, xs] / cell, 0, rows - 1).astype(int)
    k = j * cols + i
    n = np.bincount(k, minlength=rows * cols)
    many = np.maximum(n, 1)
    at = np.stack([np.bincount(k, xs + 0.5, rows * cols), np.bincount(k, ys + 0.5, rows * cols)], 1) / many[:, None]
    # the cell's middle, from where in the cell its pixels are: a half-seen cell would pull towards its seen half
    off = np.stack([np.bincount(k, view["px"][ys, xs] - (i + 0.5) * cell, rows * cols), np.bincount(k, view["py"][ys, xs] - (j + 0.5) * cell, rows * cols)], 1) / many[:, None]
    spread = np.bincount(k, (xs + 0.5 - at[k, 0]) ** 2 + (ys + 0.5 - at[k, 1]) ** 2, rows * cols) / many
    usual = np.sqrt(np.median(spread[n >= 4])) if (n >= 4).any() else 0.0
    there = (n >= 4) & (np.sqrt(spread) < 2.0 * usual + 2.0) & (np.abs(off).max(1) < 0.2 * cell)
    return there.reshape(rows, cols), at.reshape(rows, cols, 2)


def seen(view, cell=CELL):
    """Which cells of the projector a view sees at all."""
    w, h = view["size"]
    cols, rows = int(np.ceil(w / cell)), int(np.ceil(h / cell))
    ok = view["ok"]
    i, j = np.clip(view["px"][ok] / cell, 0, cols - 1).astype(int), np.clip(view["py"][ok] / cell, 0, rows - 1).astype(int)
    return np.bincount(j * cols + i, minlength=rows * cols).reshape(rows, cols) >= 2


def _sampson(F, a, b):
    ha, hb = (np.hstack([v, np.ones((len(v), 1))]) for v in (a, b))
    Fa, Fb = ha @ F.T, hb @ F
    return np.abs((hb * Fa).sum(1)) / np.sqrt(np.maximum(Fa[:, 0] ** 2 + Fa[:, 1] ** 2 + Fb[:, 0] ** 2 + Fb[:, 1] ** 2, 1e-18))


def compare(a, b, lens_a=None, lens_b=None):
    """dict(verdict: "same" | "unsure" | "other" | "little", share, off: median px at 1280 px width, both: cells in common, words)."""
    import cv2
    ta, pa = cells(a)
    tb, pb = cells(b)
    both = ta & tb
    n = int(both.sum())
    if n < ENOUGH:
        return dict(verdict="little", share=None, off=None, both=n, words="The two see too little of the same part of the picture to be checked against each other.")
    qa, qb = pa[both], pb[both]
    if lens_a is not None:
        qa = lens_a.undo(qa)
    if lens_b is not None:
        qb = lens_b.undo(qb)
    ka, kb = 1280.0 / a["ok"].shape[1], 1280.0 / b["ok"].shape[1]
    qa, qb = qa * ka, qb * kb
    d = None
    # one perspective explains a flat wall, where the line alone could not be found; take what explains more
    H, _ = cv2.findHomography(qa, qb, cv2.RANSAC, NEAR, maxIters=3000)
    if H is not None:
        r = np.linalg.norm(cv2.perspectiveTransform(qa[:, None], H)[:, 0] - qb, axis=1)
        d = r
    F, _ = cv2.findFundamentalMat(qa, qb, cv2.USAC_MAGSAC, 1.0, 0.9999, 20000)
    if F is not None and F.shape == (3, 3):
        s = _sampson(F, qa, qb)
        if d is None or (s < NEAR).mean() > (d < NEAR).mean() + 0.02:
            d = s
    if d is None:
        return dict(verdict="other", share=0.0, off=None, both=n, words="The two do not show the same projection.")
    # by chance some places lie near any line: with thoroughly mixed pairs this many would
    share = float((d < NEAR).mean())
    off = float(np.median(d[d < NEAR])) if (d < NEAR).any() else None
    verdict = "same" if share >= SAME else "other" if share < OTHER else "unsure"
    words = dict(same=f"They agree: {share:.0%} of {n} places seen by both fit together, to about {off or 0:.1f} px.",
                 unsure=f"They agree only partly: {share:.0%} of {n} places seen by both fit together. Something may have moved in between.",
                 other=f"They do not fit together ({share:.0%} of {n} places). Was the projector or the furniture moved in between, or is this a photo of another set-up?")[verdict]
    return dict(verdict=verdict, share=round(share, 3), off=None if off is None else round(off, 2), both=n, words=words)


PLACES = (("top left", "top", "top right"), ("left", "middle", "right"), ("bottom left", "bottom", "bottom right"))


def coverage(views, cell=CELL):
    """dict(count: [rows, cols] how many views see each cell, share: seen by at least one, twice: by two or more, words, missing:
    [(place, share of that ninth not seen)])."""
    n = sum(seen(v, cell).astype(int) for v in views)
    rows, cols = n.shape
    missing = []
    for j in range(3):
        for i in range(3):
            part = n[j * rows // 3:(j + 1) * rows // 3, i * cols // 3:(i + 1) * cols // 3]
            gone = float((part == 0).mean())
            if gone > 0.15:
                missing.append((PLACES[j][i], round(gone, 2)))
    missing.sort(key=lambda m: -m[1])
    share, twice = float((n > 0).mean()), float((n > 1).mean())
    words = f"{share:.0%} of the projector's picture is seen" + (f", {twice:.0%} of it from two places or more" if len(views) > 1 else "") + ". "
    words += "Still missing most: " + ", ".join(f"{p} ({g:.0%} of that part)" for p, g in missing[:3]) + "." if missing else "Nothing large is missing."
    return dict(count=n, share=share, twice=twice, missing=missing, words=words)
