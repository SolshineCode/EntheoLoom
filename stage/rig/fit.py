"""From a scan to an ordinary curved surface: pick a rectangle in the camera's picture, and find the grid (stage.mapping.warp)
that makes Stage's picture fill it, straight as the camera sees it. The result is the same thing a person makes by hand in the
Mapping view, and can be edited there."""
import numpy as np

from stage.mapping import surfaces as S
from stage.mapping import warp as W

SAMPLES = 24000


def rectangle(ok, aspect=16 / 9, holes=0.01, margin=0.02):
    """The biggest upright rectangle (x0, y0, x1, y1 in camera px) of that shape that the scan covers but for `holes`."""
    step = 4
    a = ok[:ok.shape[0] // step * step, :ok.shape[1] // step * step]
    a = a.reshape(a.shape[0] // step, step, a.shape[1] // step, step).mean(axis=(1, 3)) > 0.5
    sums = np.pad(np.cumsum(np.cumsum(a.astype(np.int64), 0), 1), ((1, 0), (1, 0)))
    rows, cols = a.shape
    for h in range(min(rows, int(cols / aspect)), 5, -1):
        w = max(1, int(round(h * aspect)))
        if w > cols:
            continue
        full = sums[h:, w:] - sums[:-h, w:] - sums[h:, :-w] + sums[:-h, :-w]
        if full.max() >= (1 - holes) * w * h:
            at = np.argwhere(full >= full.max() - 0.002 * w * h)
            y, x = at[np.abs(at - np.array([(rows - h) / 2, (cols - w) / 2])).sum(1).argmin()]
            m = margin * h * step
            return (float(x * step + m * aspect), float(y * step + m), float((x + w) * step - m * aspect), float((y + h) * step - m))
    raise ValueError("the scan covers no usable area of that shape")


def straightened(img, lens):
    """A photo (or a yes/no picture) as a lens without bend would have drawn it."""
    if not lens.bend:
        return img
    import cv2
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    q = lens.redo(np.stack([xx, yy], -1)).astype(np.float32) - 0.5
    if img.dtype == bool:
        return cv2.remap(img.astype(np.uint8), q[..., 0], q[..., 1], cv2.INTER_NEAREST).astype(bool)
    return cv2.remap(np.asarray(img, np.float32), q[..., 0], q[..., 1], cv2.INTER_LINEAR)


def _parts(a, b, n=2048):
    """The rows of the fit, a few thousand at a time: for a fine grid all of them together take 50 MB, and three times that to solve."""
    for k in range(0, len(a), n):
        yield slice(k, k + n), (b[k:k + n, :, None] * a[k:k + n, None, :]).reshape(len(a[k:k + n]), -1)


def _solve(a, b, q, rough, w=None):
    """The grid's points for the places q, from what each place is made of along (a) and across (b). By the normal equations: a few
    hundred unknowns, held together by `rough`, so nothing is lost and the memory does not grow with the number of places."""
    G, y = rough.T @ rough, np.zeros((a.shape[1] * b.shape[1], q.shape[1]))
    for at, B in _parts(a, b):
        v = q[at]
        if w is not None:
            B, v = B * w[at, None], v * w[at, None]
        G += B.T @ B
        y += B.T @ v
    try:
        return np.linalg.solve(G, y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(G, y, rcond=None)[0]


def _rough(cols, rows, weight):
    """Rows that ask neighbouring points of the grid to lie evenly, weakly: they carry the shape across holes."""
    n, out = (cols + 1) * (rows + 1), []
    for j in range(rows + 1):
        for i in range(cols + 1):
            k = j * (cols + 1) + i
            for step, inside in ((1, 0 < i < cols), (cols + 1, 0 < j < rows)):
                if inside:
                    r = np.zeros(n)
                    r[k], r[k - step], r[k + step] = -2.0 * weight, weight, weight
                    out.append(r)
    return np.array(out) if out else np.zeros((0, n))


def square(area):
    """The perspective from an area of the (straightened) photo to the picture's 0..1 square. `area` is a rectangle
    (x0, y0, x1, y1), or four corners: top left, top right, bottom right, bottom left."""
    import cv2
    if len(area) == 4 and np.ndim(area[0]) == 0:
        x0, y0, x1, y1 = area
        area = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    return cv2.getPerspectiveTransform(np.array(area, np.float32), np.array(W.UNIT, np.float32)).astype(float)


def grid(scan, rect, cols=8, rows=8, curve="smooth", smooth=0.02, seed=0, lens=None, use=None):
    """(surface, report): a surface of the scan's projector whose picture fills `rect` of the camera's view (a rectangle, or
    four corners: see `square`). 1 x 1 is the plain quad: what four corners alone can do. With a `lens` the area is one of
    the straightened view; `use` (bool, photo-shaped) limits the pixels looked at."""
    if not all(isinstance(n, int) and 1 <= n <= W.MAX_CELLS for n in (cols, rows)) or curve not in W.CURVES:
        raise ValueError(f"cols and rows are whole numbers from 1 to {W.MAX_CELLS}, curve is {' or '.join(W.CURVES)}")
    import cv2
    ys, xs = np.nonzero(scan["ok"] if use is None else scan["ok"] & use)
    c = np.stack([xs + 0.5, ys + 0.5], axis=1)
    if len(c):
        st = cv2.perspectiveTransform((c if lens is None else lens.undo(c))[:, None], square(rect))[:, 0]
        inside = ((st >= 0.0) & (st <= 1.0)).all(axis=1)
        st, xs, ys = st[inside], xs[inside], ys[inside]
    if len(xs) < 40 * (cols + 1) * (rows + 1):
        raise ValueError("too little of that part was measured for a grid this fine")
    pick = np.random.default_rng(seed).permutation(len(xs))
    n = min(4000, len(pick) // 4)
    held, pick = pick[:n], pick[n:n + SAMPLES]                    # the report uses places the fit never saw
    q = np.stack([scan["px"][ys, xs], scan["py"][ys, xs]], axis=1).astype(float)
    P = None
    if cols * rows == 1:
        H, _ = cv2.findHomography(st[pick], q[pick], cv2.RANSAC, 6.0)
        corners = cv2.perspectiveTransform(np.array(W.UNIT)[:, None], H)[:, 0]
    else:
        a, b = W.basis(cols, st[pick, 0], curve), W.basis(rows, st[pick, 1], curve)
        rough = _rough(cols, rows, smooth * np.sqrt(len(pick) / (a.shape[1] * b.shape[1])))
        w = None
        for _ in range(6):
            P = _solve(a, b, q[pick], rough, w)
            r = np.linalg.norm(np.stack([((b @ v.reshape(rows + 1, cols + 1)) * a).sum(1) for v in P.T], 1) - q[pick], axis=1)
            w = np.sqrt(1.0 / np.maximum(1.0, r / max(1.5 * np.median(r), 0.05)))     # places far off count less
        corners = np.array([P[j * rows * (cols + 1) + i * cols] for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))])
    out = S.SurfaceSet(scan["size"], [S.new_surface(1, scan["size"], "Measured")])

    def do(op, **kw):
        if not out.apply(S.validate_cmd(dict(kw, cmd="surf", op=op, id=1))):
            raise ValueError("the measured shape does not fit the projector's picture")
    do("corners", pts=[[float(v) for v in c] for c in corners])
    if P is not None:
        do("warp", mode="grid", cols=cols, rows=rows, curve=curve)
        do("warp_points", pts=[[k % (cols + 1), k // (cols + 1), float(x), float(y)] for k, (x, y) in enumerate(P)])
    surf = out.get(1)
    off = np.linalg.norm(places(surf, st[held]) - q[held], axis=1)
    return surf, dict(rect=np.round(np.array(rect, float), 1).tolist(), residual_px=round(float(np.median(off)), 3), residual_p95=round(float(np.percentile(off, 95)), 3),
                      folded=len(W.folded(surf["warp"])) if W.active(surf) else 0)


def places(s, st):
    """Projector places of picture places st (n, 2) of a surface."""
    p = st = np.asarray(st, float)
    if W.active(s):
        p = W.at_points(s["warp"], st)
    q = np.hstack([p, np.ones((len(p), 1))]) @ np.array(W.to_px_matrix(s)).T
    return q[:, :2] / q[:, 2:]


def store_of(surface, size):
    """A mapping store holding just this surface, for drawing."""
    from stage.mapping.outputs import MappingStore
    st = MappingStore(None, program_size=(1280, 720))
    st.attach_output(None, size)
    st.command(dict(cmd="surf", op="replace", surfaces=[surface]))
    return st
