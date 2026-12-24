"""A still picture whose every part says which projector pixels it is, and reading it back from one photo taken anywhere.

The scan needs a camera that stands still for a minute. A phone in the hand does not, so here everything is in one picture: a field of
small square markers (ArUco), each with its own number. A marker found in a photo gives four exact pairs of projector pixel and photo
place. Nothing is assumed about the camera, its lens, where it stands or what the light falls on: each marker is read by itself, and
is believed when its neighbours on the projector are also its neighbours in the photo, roughly where it says they are. So a corner,
a fold of cloth or a table edge between two markers does no harm, and a few false ones are thrown out.

    pattern(size, "large" | "small")      the picture. "large" survives a blurred or distant photo; "small" is finer, for thin things
    read(photo, size)                     a Reading. NoMatch says in plain words why there is none
    view(reading, photo)                  the same as a dense map photo -> projector, in the form a scan has

Between markers the map is filled in only where two or more neighbours agree on a smooth surface; across a jump it stays empty."""
from typing import NamedTuple

import numpy as np

LEVEL = 210                    # of 255: full white glares in a phone's photo of a dark room
KINDS = dict(                  # dictionary, modules across a marker with its black border, blank modules round it, markers wanted across
    large=("DICT_APRILTAG_36h11", 8, 2, 24),
    small=("DICT_6X6_1000", 8, 2, 40),
)
LEAST = 6                      # markers that must agree with each other for a photo to count
LONG = 4200                    # photo px: a longer photo is made smaller first
WORK = 1600                    # px across the dense map


class NoMatch(ValueError):
    """Why a photo tells nothing, and what to do about it."""


class Layout(NamedTuple):
    kind: str
    module: int                # projector px
    cell: int                  # projector px from marker to marker
    cols: int
    rows: int
    x0: int
    y0: int

    @property
    def count(self):
        return self.cols * self.rows

    def corners(self, i):
        """Projector places (n, 4, 2) of markers' corners: top left, top right, bottom right, bottom left."""
        i = np.asarray(i, int)
        _, across, gap, _ = KINDS[self.kind]
        a = np.stack([self.x0 + (i % self.cols) * self.cell, self.y0 + (i // self.cols) * self.cell], -1) + gap * self.module / 2.0
        w = across * self.module
        return a[:, None] + np.array([(0, 0), (w, 0), (w, w), (0, w)], float)


class Reading(NamedTuple):
    layout: Layout
    ids: np.ndarray            # (n,)
    photo: np.ndarray          # (n, 4, 2) corners in the photo, pixels (continuous)
    size: tuple                # the projector's
    shape: tuple               # the photo's (width, height)
    dropped: int               # markers that were seen but did not agree with the others

    @property
    def projector(self):
        return self.layout.corners(self.ids)

    @property
    def share(self):
        return len(self.ids) / self.layout.count


def layout(size, kind="large"):
    dictionary, across, gap, want = KINDS[kind]
    n = _dictionary(kind).bytesList.shape[0]
    module = max(2, round(size[0] / want / (across + gap)))
    while True:
        cell = module * (across + gap)
        cols, rows = size[0] // cell, size[1] // cell
        if cols * rows <= n:
            return Layout(kind, module, cell, cols, rows, (size[0] - cols * cell) // 2, (size[1] - rows * cell) // 2)
        module += 1


def _dictionary(kind):
    import cv2
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, KINDS[kind][0]))


def pattern(size, kind="large", level=LEVEL):
    """The still picture, uint8 grey, black markers on grey-white."""
    import cv2
    lay, d = layout(size, kind), _dictionary(kind)
    across = KINDS[kind][1]
    img = np.full((size[1], size[0]), level, np.uint8)
    for i, c in enumerate(lay.corners(np.arange(lay.count))):
        x, y = (int(v) for v in c[0])
        one = cv2.aruco.generateImageMarker(d, i, across) // 255 * level
        img[y:y + across * lay.module, x:x + across * lay.module] = np.kron(one, np.ones((lay.module, lay.module), np.uint8))
    return img


# ---------------------------------------------------------------------------------------------- reading

def _detector(kind):
    import cv2
    p = cv2.aruco.DetectorParameters()
    p.adaptiveThreshWinSizeMin, p.adaptiveThreshWinSizeMax, p.adaptiveThreshWinSizeStep = 5, 45, 10
    p.minMarkerPerimeterRate, p.maxMarkerPerimeterRate = 0.006, 2.0
    p.polygonalApproxAccuracyRate = 0.05
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize, p.relativeCornerRefinmentWinSize = 5, 0.25
    p.errorCorrectionRate = 0.4 if kind == "large" else 0.2        # the small ones differ by less from each other
    p.perspectiveRemovePixelPerCell = 6
    p.minOtsuStdDev = 3.0
    return cv2.aruco.ArucoDetector(_dictionary(kind), p)


def _evened(g):
    """The photo with its light evened out: a dark cloth beside a glaring wall."""
    import cv2
    return cv2.createCLAHE(clipLimit=4.0, tileGridSize=(12, 12)).apply(g)


def _found(g, kind, n):
    """{id: corners (4, 2)} from several looks at one grey photo; for a number seen twice the bigger one."""
    import cv2
    det, out = _detector(kind), {}
    for img, k in ((g, 1.0), (_evened(g), 1.0), (cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), 0.5)):
        if min(img.shape) < 60:
            continue
        got, ids, _ = det.detectMarkers(img)
        for q, i in zip(got or (), ids.ravel() if ids is not None else ()):
            q = q.reshape(4, 2).astype(float) / k + (0.5 if k == 1.0 else 1.0)      # OpenCV counts from pixel middles
            if i < n and (int(i) not in out or _area(q) > 1.3 * _area(out[int(i)])):
                out[int(i)] = q
    return out


def _area(q):
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1)))


def _signed(q):
    x, y = q[..., 0], q[..., 1]
    return 0.5 * (x * np.roll(y, -1, -1) - y * np.roll(x, -1, -1)).sum(-1)


def _homographies(a, b):
    """The perspective a[k] -> b[k] for many quads at once: (n, 3, 3)."""
    n = len(a)
    A, y = np.zeros((n, 8, 8)), np.zeros((n, 8))
    for c in range(4):
        u, v, x, w = a[:, c, 0], a[:, c, 1], b[:, c, 0], b[:, c, 1]
        A[:, 2 * c, 0], A[:, 2 * c, 1], A[:, 2 * c, 2], A[:, 2 * c, 6], A[:, 2 * c, 7] = u, v, 1, -u * x, -v * x
        A[:, 2 * c + 1, 3], A[:, 2 * c + 1, 4], A[:, 2 * c + 1, 5], A[:, 2 * c + 1, 6], A[:, 2 * c + 1, 7] = u, v, 1, -u * w, -v * w
        y[:, 2 * c], y[:, 2 * c + 1] = x, w
    good = np.abs(np.linalg.det(A)) > 1e-30
    A[~good] = np.eye(8)
    h = np.linalg.solve(A, y[..., None])[..., 0]
    h[~good] = np.nan
    return np.concatenate([h, np.ones((n, 1))], 1).reshape(n, 3, 3)


def _apply(H, p):
    q = np.einsum("...ij,...j->...i", H, np.concatenate([p, np.ones(p.shape[:-1] + (1,))], -1))
    return q[..., :2] / q[..., 2:]


def _believed(ids, photo, lay):
    """Which markers agree with at least two neighbours (one, at the field's corners) about where they are in the photo."""
    n = len(ids)
    at = {int(i): k for k, i in enumerate(ids)}
    pr = lay.corners(ids)
    c = pr.mean(1)
    H = _homographies(pr - c[:, None], photo)
    side = np.sqrt(np.maximum(np.abs(_signed(photo)), 1e-9))
    turn = np.sign(np.median(np.sign(_signed(photo))))
    keep = np.sign(_signed(photo)) == turn
    mid = photo.mean(1)
    while True:
        votes, near = np.zeros(n, int), np.zeros(n, int)
        for k, i in enumerate(ids):
            if not keep[k]:
                continue
            r, col = divmod(int(i), lay.cols)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    j = at.get((r + dr) * lay.cols + col + dc) if (dr or dc) and 0 <= col + dc < lay.cols and 0 <= r + dr < lay.rows else None
                    if j is None or not keep[j]:
                        continue
                    near[k] += 1
                    want = _apply(H[k], c[j] - c[k])
                    back = _apply(H[j], c[k] - c[j])
                    far = min(np.linalg.norm(want - mid[j]) / side[k], np.linalg.norm(back - mid[k]) / side[j])
                    like = max(side[j], side[k]) / max(min(side[j], side[k]), 1e-9)
                    votes[k] += far < 0.9 and like < 2.5
        new = keep & (votes >= 2)
        if (new == keep).all():
            return keep
        keep = new


def _unswollen(ids, photo, lay):
    """Light swells into the dark in a photo (glare, blur, the camera's own curve), so black squares come out a little small. By how
    much is known: neighbours stand a cell apart. Their corners are moved out by that much, the same for the whole photo."""
    at, mid = {int(i): k for k, i in enumerate(ids)}, photo.mean(1)
    share = KINDS[lay.kind][1] * lay.module / lay.cell              # of a cell that a marker is wide
    short = []
    for i, k in at.items():
        col = i % lay.cols
        a, b = at.get(i - 1) if col else None, at.get(i + 1) if col + 1 < lay.cols else None
        if a is not None and b is not None:
            cell = (mid[b] - mid[a]) / 2
            wide = (photo[k][1] + photo[k][2] - photo[k][0] - photo[k][3]) / 2
            short.append((np.linalg.norm(cell) * share - np.linalg.norm(wide)) / 2)
    if len(short) < 8:
        return photo
    by = float(np.clip(np.median(short), -3.0, 6.0))
    side = np.sqrt(np.maximum(np.abs(_signed(photo)), 1.0))
    return mid[:, None] + (photo - mid[:, None]) * (1 + 2 * by / side)[:, None, None]


def read(photo, size, kinds=("large", "small")):
    """What a photo (uint8, grey or RGB) shows of the pattern. Tries each kind and keeps the one with the most markers."""
    import cv2
    g = photo if photo.ndim == 2 else cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    full = g.shape[::-1]
    k = min(1.0, LONG / max(full))
    if k < 1.0:
        g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    best, seen = None, 0
    for kind in kinds:
        lay = layout(size, kind)
        got = _found(g, kind, lay.count)
        seen = max(seen, len(got))
        if len(got) < 3:
            continue
        ids = np.array(sorted(got))
        q = np.array([got[int(i)] for i in ids]) / k
        ok = _believed(ids, q, lay)
        if best is None or ok.sum() > len(best.ids):
            best = Reading(lay, ids[ok], _unswollen(ids[ok], q[ok], lay), tuple(size), tuple(full), int((~ok).sum()))
        if ok.sum() > 0.4 * lay.count:
            break
    if best is None or len(best.ids) < LEAST:
        raise NoMatch(_why(g, 0 if best is None else len(best.ids), seen))
    return best


LIKE = 0.70                    # how alike a square must be to what was projected there, to count without having been read
FINE = 4                       # px a module, when squares are laid straight to be compared


def grown(reading, photo):
    """The reading with the squares that could not be read by themselves: dark, small, slanted or half behind a leaf. What is projected there is known, and the squares beside it
    say roughly where it must be; so each is laid straight and compared with it, from neighbour to neighbour, until no more are found."""
    import cv2
    lay = reading.layout
    g = (photo if photo.ndim == 2 else cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)).astype(np.float32)
    full = pattern(reading.size, lay.kind).astype(np.float32)
    all_ = lay.corners(np.arange(lay.count))
    mid = all_.mean(1)
    half, m = lay.cell / 2.0, lay.module
    n, slack = int(round(lay.cell / m * FINE)), 2 * FINE                     # a cell, and how far beside its place it is looked for
    know = {int(i): q for i, q in zip(reading.ids, reading.photo)}
    tried = {}
    straight = np.array([[m / FINE, 0, 0], [0, m / FINE, 0], [0, 0, 1.0]])

    def laid(i, H, more):
        """The photo round square i as H (projector px beside its middle -> photo) lays it straight, `more` px wider on each side."""
        S = np.array([[1, 0, -half - (more - 0.5) * m / FINE], [0, 1, -half - (more - 0.5) * m / FINE], [0, 0, 1.0]]) @ straight
        C = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1.0]])
        return cv2.warpPerspective(g, C @ H @ S, (n + 2 * more, n + 2 * more), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    want = {}

    def shown(i):
        if i not in want:
            S = np.array([[1, 0, mid[i][0] - half + 0.5 * m / FINE - 0.5], [0, 1, mid[i][1] - half + 0.5 * m / FINE - 0.5], [0, 0, 1.0]]) @ straight
            want[i] = cv2.warpPerspective(full, S, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        return want[i]

    def look(i, H):
        """(likeness, corrected H) of square i near where H puts it."""
        a, t = laid(i, H, slack), shown(i)
        if a.max() - a.min() < 4:
            return 0.0, H
        r = cv2.matchTemplate(a, t, cv2.TM_CCOEFF_NORMED)
        y, x = np.unravel_index(r.argmax(), r.shape)
        if r[y, x] < 0.45:
            return float(r[y, x]), H
        W = np.array([[1, 0, x], [0, 1, y]], np.float32)
        try:
            c, W = cv2.findTransformECC(t, a, W, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-4), None, 3)
        except cv2.error:
            return float(r[y, x]), H
        if np.abs(W[:, :2] - np.eye(2)).max() > 0.35 or np.abs(W[:, 2] - slack).max() > 1.6 * slack:
            return 0.0, H
        # the straight picture's px -> projector px beside the middle, before and after
        A = np.array([[1, 0, -half - (slack - 0.5) * m / FINE], [0, 1, -half - (slack - 0.5) * m / FINE], [0, 0, 1.0]]) @ straight
        B = np.array([[1, 0, -half + 0.5 * m / FINE], [0, 1, -half + 0.5 * m / FINE], [0, 0, 1.0]]) @ straight
        return float(c), H @ A @ np.vstack([W, [0, 0, 1]]) @ np.linalg.inv(B)
    H = {i: _homographies((all_[i] - mid[i])[None], q[None])[0] for i, q in know.items()}
    todo = list(know)
    while todo:
        more = []
        for i in todo:
            r, col = divmod(i, lay.cols)
            for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                j = (r + dr) * lay.cols + col + dc
                if not (0 <= r + dr < lay.rows and 0 <= col + dc < lay.cols) or j in know or tried.get(j, 0) >= 4:
                    continue
                tried[j] = tried.get(j, 0) + 1
                D = np.eye(3)
                D[:2, 2] = mid[j] - mid[i]
                like, new = look(j, H[i] @ D)
                if like >= LIKE:
                    know[j], H[j] = _apply(new[None], all_[j] - mid[j]), new
                    more.append(j)
        todo = more
    ids = np.array(sorted(know))
    return reading._replace(ids=ids, photo=np.array([know[int(i)] for i in ids]))


def _why(g, good, seen):
    """What is most likely wrong with a photo that shows too little of the pattern."""
    import cv2
    small = cv2.resize(g, (640, max(1, round(640 * g.shape[0] / g.shape[1]))), interpolation=cv2.INTER_AREA)
    burnt, dark = float((small >= 250).mean()), float(np.percentile(small, 98))
    sharp = float(cv2.Laplacian(small, cv2.CV_32F).var())
    head = "The pattern could not be read in this photo" + (f" (only {max(good, seen)} of its squares)" if max(good, seen) else "") + ". "
    if dark < 40:
        return head + "It is very dark: hold the phone still for a moment longer, without flash."
    if burnt > 0.15:
        return head + "It is overexposed: tap the projection on the phone's screen before taking the photo, so that it gets darker."
    if sharp < 25.0:
        return head + "It is blurred: hold the phone still, tap the projection to focus, and take it again."
    return head + "Is the pattern still on the wall, does it fill a good part of the photo, and is nothing in front of the lens?"


# ---------------------------------------------------------------------------------------------- a dense map

SMOOTH = 0.20                  # of a cell: neighbours that put the gap between them further apart than this lie on different things


def view(reading, photo, work=WORK):
    """The reading as a scan has it: dict(px, py, ok, sigma, white, black, photo, size, markers). The photo is made `work` px wide.
    `sigma` is a guess from how many photo pixels a projector pixel has; `white` and `black` are what is lit and what is not."""
    import cv2
    w0, h0 = reading.shape
    k = min(1.0, work / w0)
    w, h = max(1, round(w0 * k)), max(1, round(h0 * k))
    img = cv2.resize(photo, (w, h), interpolation=cv2.INTER_AREA) if k < 1.0 else photo
    kk = np.array([w / w0, h / h0])
    pr, ph = reading.projector, reading.photo * kk
    quads, places = _pieces(reading, pr, ph)
    px, py = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    ok, sigma = np.zeros((h, w), bool), np.full((h, w), 9.9, np.float32)
    H = _homographies(quads, places)
    scale = np.sqrt(np.abs(_signed(places)) / np.maximum(np.abs(_signed(quads)), 1e-9))           # projector px per photo px
    for q, m, s in zip(quads, H, scale):
        if not np.isfinite(m).all():
            continue
        x0, y0 = np.maximum(np.floor(q.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 1, (w, h))
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        part = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(part, np.rint((q - (x0, y0) - 0.5) * 16).astype(np.int32), 1, cv2.LINE_8, 4)
        yy, xx = np.nonzero(part)
        to = _apply(m[None], np.stack([xx + x0 + 0.5, yy + y0 + 0.5], -1).astype(float))
        px[yy + y0, xx + x0], py[yy + y0, xx + x0] = to[:, 0], to[:, 1]
        ok[yy + y0, xx + x0], sigma[yy + y0, xx + x0] = True, 0.35 * s
    ok &= (px > -0.5) & (py > -0.5) & (px < reading.size[0] + 0.5) & (py < reading.size[1] + 0.5)
    g = (img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)).astype(np.float32)
    return dict(px=px, py=py, ok=ok, sigma=sigma, white=np.where(ok, 255.0, g).astype(np.float32), black=np.where(ok, 0.0, g).astype(np.float32),
                photo=img, size=tuple(reading.size), markers=len(reading.ids))


def _pieces(reading, pr, ph):
    """Quads of the photo and the projector places of their corners: every marker, and the gaps between neighbours that lie on one
    smooth surface."""
    lay = reading.layout
    at = {int(i): k for k, i in enumerate(reading.ids)}
    c = pr.mean(1)
    H = _homographies(pr - c[:, None], ph)
    quads, places = [ph[k] for k in range(len(ph))], [pr[k] for k in range(len(pr))]
    limit = SMOOTH * lay.cell

    def one(i, j):
        """Do two markers agree about each other's corners? In projector px, so that a slanted view counts like a straight one."""
        a, b = _apply(H[i][None], pr[j] - c[i]), _apply(H[j][None], pr[i] - c[j])
        si, sj = (np.sqrt(abs(_signed(pr[k])) / max(abs(_signed(ph[k])), 1e-9)) for k in (i, j))
        return np.linalg.norm(a - ph[j], axis=1).max() * sj < limit and np.linalg.norm(b - ph[i], axis=1).max() * si < limit
    joined = {}
    for i, k in at.items():
        r, col = divmod(i, lay.cols)
        for name, dr, dc in (("right", 0, 1), ("below", 1, 0)):
            j = at.get((r + dr) * lay.cols + col + dc) if col + dc < lay.cols and r + dr < lay.rows else None
            if j is not None and one(k, j):
                joined[(i, name)] = j
                mine, its = ((1, 2), (3, 0)) if name == "right" else ((3, 2), (1, 0))
                quads.append(np.array([ph[k][mine[0]], ph[j][its[1]], ph[j][its[0]], ph[k][mine[1]]]))
                places.append(np.array([pr[k][mine[0]], pr[j][its[1]], pr[j][its[0]], pr[k][mine[1]]]))
    for i, k in at.items():                                        # the little square between four
        a, b = (i, "right"), (i, "below")
        if a in joined and b in joined and (i + lay.cols, "right") in joined and (i + 1, "below") in joined:
            r, d, x = at[i + 1], at[i + lay.cols], at[i + lay.cols + 1]
            quads.append(np.array([ph[k][2], ph[r][3], ph[x][0], ph[d][1]]))
            places.append(np.array([pr[k][2], pr[r][3], pr[x][0], pr[d][1]]))
    return np.array(quads), np.array(places)
