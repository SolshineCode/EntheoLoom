"""Does the picture still lie where it belongs? Three still pictures say it, also when webcam AND projector were moved.

The room's own marks (wood, cloth, leaves, a socket) and its long clean edges (a corner, a table, the border of a cloth) are found again in the photo of now, wherever the webcam
stands. The old scan says which projector pixel lit each THEN; a still picture of coded squares (stage.rig.markers) says which one lights it NOW. The difference is the projector's
movement alone: the webcam's place drops out, and so does the depth of the room.

A projector that moves takes every part of the picture along; a cloth or a leaf that moves takes only its own. So the parts of the picture vote (`compare`): nothing moved when most of
those that have anything to say are where they were, and what is not is named (`loose`). Bare wall says nothing and is not counted against it.

    check(cam, scan)           the three pictures (dark, even grey, coded squares) and the answer, as a dict
    compare(old, new, rough)   Fit of two views; a view is a scan, or a photo of the coded squares (rough)
    moved(turn, size)          how far that is, in projector px, and which way
    projector_view(scan)       the room as the PROJECTOR sees it: the picture on which a person sees at once whether the map fits

What it is good for, on one real room with a loose cloth over a third of the picture. Scan against scan: 0.4 px where nothing had moved; after moves of 13 to 26 px three scans agree with
each other to about 2 px, 5 to 11 at the corners; pushed 3 to 57 px on purpose, right to 0.4 px. Three stills against a scan: the unmoved room is recognised although the cloth hung 5 to 9 px
elsewhere, and so is a push of 5 px or more; but how to put it back is then often not known well enough, and `unsure` says so (it was 4 when the answer was 3 px off, and 10 to 26 when it
was 5 to 11 off). Then a scan settles it. Laying two views over each other by their light alone was off by 3 to 4 px on unmoved pairs while calling itself 0.96 sure: not used.

A bare room without marks gives no answer, and says so. Ordinary arithmetic on pictures: no network, no model, no account."""
from typing import NamedTuple

import numpy as np

AGREE = 40                     # marks that must be found again before a movement is believed
SHARE = 0.30                   # of the pairs must agree: fewer is chance
FIRST = 12                     # agreeing marks that are enough to look again more closely
FAR = 0.17                     # of the picture's width: further it is not looked for
STILL, ROUGH = 2.5, 4.0        # projector px: less than this is the error of the measurement; of a scan, and of the coded squares
COLS, ROWS = 6, 4              # the picture in parts. A part speaks when it has enough marks or edges; bare wall is silent and counts neither way
MOST, FEW = 0.55, 5            # share of the speaking parts that must agree, and at least how many
EXACT = 5.0                    # projector px: an answer less sure than this is not used to put the picture back
WIDE = 960                     # px across a projector's view


class Marks(NamedTuple):
    photo: object              # (n, 2) places in the photo
    projector: object          # (n, 2) the projector px that light them
    look: object               # (n, 128)
    size: tuple                # the projector's


class Fit(NamedTuple):
    turn: object               # 3 x 3 in projector px, old places -> new ones; the identity when nothing moved; None when there is no sure answer
    still: bool                # nothing moved, but for what `loose` names
    typical: object            # projector px: how far the agreeing marks and edges lie from where they were
    agree: int                 # parts of the picture that agree
    of: int                    # parts that have anything to say
    marks: int                 # marks found again
    edges: int                 # clean edges found again
    loose: tuple               # where things moved by themselves: "lower right", ...
    webcam: object             # photo px the marks moved in the photo, typically: the webcam's own movement mostly
    unsure: float = 0.0        # projector px by which the answer may be off over most of the picture
    doubt: object = None       # the same for each part of the picture, [ROWS, COLS]


def marks(view, most=12000):
    """The room's marks in a view (px, py, ok, size and `white`: a photo in even light)."""
    import cv2

    from .drift import _then
    g = np.log1p(np.maximum(np.asarray(view["white"], np.float32), 0))
    g = cv2.createCLAHE(6.0, (16, 9)).apply((np.clip(g / max(float(np.percentile(g, 99.5)), 1e-3), 0, 1) * 255).astype(np.uint8))
    where = cv2.dilate(view["ok"].astype(np.uint8), np.ones((5, 5), np.uint8)) * 255
    found, look = cv2.SIFT_create(most, contrastThreshold=0.008, edgeThreshold=12).detectAndCompute(g, where)
    none = Marks(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 128), np.float32), tuple(view["size"]))
    if look is None or not len(found):
        return none
    at = np.array([k.pt for k in found], float) + 0.5
    px = _then(view, at, 3)
    m = np.isfinite(px[:, 0])
    look = np.sqrt(look / np.maximum(look.sum(1, keepdims=True), 1e-6)).astype(np.float32)      # alike in the ways that matter, whatever the contrast
    return Marks(at[m], px[m], look[m], tuple(view["size"]))


def _fitted(p, q):
    """(H, which pairs agree) or (None, none)."""
    import cv2
    H, good = cv2.findHomography(p, q, cv2.USAC_MAGSAC, 4.0, maxIters=20000, confidence=0.9999)
    if H is None or not np.isfinite(H).all():
        return None, np.zeros(len(p), bool)
    return H, good.ravel() > 0


def _guided(a, b, H, reach=14.0):
    """Pairs again, now that it is known roughly where each mark must be: only marks there are asked, so that also a mark with twins elsewhere finds its own. (i, j)."""
    want, i_, j_ = _go(H, a.projector), [], []
    cell = lambda p: np.floor(p / reach).astype(int)
    at = {}
    for j, c in enumerate(map(tuple, cell(b.projector))):
        at.setdefault(c, []).append(j)
    for i, (c, w) in enumerate(zip(cell(want), want)):
        near = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in at.get((c[0] + dx, c[1] + dy), ())]
        if not near:
            continue
        near = np.array(near)
        near = near[np.linalg.norm(b.projector[near] - w, axis=1) < reach]
        if len(near):
            d = np.linalg.norm(b.look[near] - a.look[i], axis=1)
            k = int(d.argmin())
            if d[k] < 0.62 and (len(d) < 2 or d[k] < 0.88 * np.partition(d, 1)[1]):
                i_.append(i)
                j_.append(near[k])
    return np.array(i_, int), np.array(j_, int)


def _light(view):
    """The light on every projector px, narrow gaps bridged: (logarithm, known)."""
    import cv2
    W, H = view["size"]
    ok = view["ok"]
    i, j = np.clip(view["px"][ok], 0, W - 1).astype(int), np.clip(view["py"][ok], 0, H - 1).astype(int)
    l = np.log1p(np.maximum(np.asarray(view["white"], np.float32) - view["black"], 0)[ok])
    t, n = (np.bincount(j * W + i, w, W * H).reshape(H, W).astype(np.float32) for w in (l, np.ones(len(i))))
    out, known = np.zeros((H, W), np.float32), np.zeros((H, W), bool)
    for s in (1.2, 2.5, 5.0):
        a, b = cv2.GaussianBlur(t, (0, 0), s), cv2.GaussianBlur(n, (0, 0), s)
        m = ~known & (b > 0.06)
        out[m] = (a / np.maximum(b, 1e-6))[m]
        known |= m
    return out, known


def edges(old, new, T=None, reach=16, half=34):
    """Long clean edges (a corner of the room, a cloth, a table) in the projector's view: (n, 5): place x, y, the direction across it, and how far it lies further that way now.
    An edge says nothing about movement along itself. T: where the picture is thought to lie now (old places -> new ones); the edges are looked for near there."""
    import cv2
    T = np.eye(3) if T is None else T
    a, ka = _light(old)
    b, kb = _light(new)
    g = cv2.GaussianBlur(a, (0, 0), 2)
    steep = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(g, cv2.CV_32F, 0, 1, scale=1 / 8))
    e = cv2.Canny((np.clip(g / max(float(g.max()), 1e-3), 0, 1) * 255).astype(np.uint8), 12, 30)
    e[(steep < 0.012) | (cv2.erode(ka.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(e, connectivity=8)
    t, across, out = np.arange(-half, half + 1.0), np.arange(-8, 9, 2.0), []
    for k in range(1, n):
        x0, y0, w, h = stats[k, :4]
        if max(w, h) < 70:
            continue
        ys, xs = np.nonzero(lab[y0:y0 + h, x0:x0 + w] == k)
        xs, ys = xs + x0, ys + y0
        for q in range(0, len(xs), max(len(xs) // 40, 24)):
            near = (np.abs(xs - xs[q]) < 18) & (np.abs(ys - ys[q]) < 18)
            p = np.stack([xs[near], ys[near]], 1).astype(float)
            c = p.mean(0)
            _, s, v = np.linalg.svd(p - c, full_matrices=False)
            if len(p) < 14 or s[1] > 0.16 * s[0]:
                continue                                              # not straight here
            X, Y = ((c[i] + v[1][i] * t[None] + v[0][i] * across[:, None]).astype(np.float32) for i in (0, 1))
            N = _go(T, np.stack([X.ravel(), Y.ravel()], 1)).astype(np.float32)
            U, V = N[:, 0].reshape(X.shape), N[:, 1].reshape(X.shape)
            f = lambda im, x, y, how=cv2.INTER_LINEAR: cv2.remap(im, x, y, how)
            if min(f(ka.astype(np.uint8), X, Y, cv2.INTER_NEAREST).mean(), f(kb.astype(np.uint8), U, V, cv2.INTER_NEAREST).mean()) < 0.93:
                continue
            A, B = np.median(f(a, X, Y), 0), np.median(f(b, U, V), 0)
            core = A[reach:-reach] - A[reach:-reach].mean()
            if np.ptp(core) < 0.12:
                continue
            r = []
            for z in range(-reach, reach + 1):
                u = B[reach + z:len(B) - reach + z]
                u = u - u.mean()
                r.append(float(core @ u / max(np.linalg.norm(core) * np.linalg.norm(u), 1e-6)))
            i = int(np.argmax(r))
            if r[i] < 0.95 or not 0 < i < 2 * reach:
                continue
            d = r[i - 1] - 2 * r[i] + r[i + 1]
            z = i - reach + (0.0 if abs(d) < 1e-9 else 0.5 * (r[i - 1] - r[i + 1]) / d)
            now, on = _go(T, np.array([c + z * v[1], c + z * v[1] + v[0]]))       # the edge's line now
            n1 = np.array([now[1] - on[1], on[0] - now[0]]) * (-1 if v[1] @ [v[0][1], -v[0][0]] > 0 else 1)
            n1 = n1 / np.linalg.norm(n1)
            out.append((*c, *n1, (now - c) @ n1))
    return np.array(out).reshape(-1, 5)


def _part(p, size):
    return np.clip((p[:, 0] / size[0] * COLS).astype(int), 0, COLS - 1) + COLS * np.clip((p[:, 1] / size[1] * ROWS).astype(int), 0, ROWS - 1)


def _crowd(d, near):
    """(the middle of the densest crowd of these movements, its share of them). Half the pairs are chance and lie anywhere: a median of all says nothing, the crowd does."""
    n = (np.linalg.norm(d[:, None] - d[None], axis=2) < near).sum(1)
    k = int(n.argmax())
    m = np.linalg.norm(d - d[k], axis=1) < near
    return np.median(d[m], axis=0), m


def _parts(T, p, q, e, size, near):
    """(parts that agree with T, parts that speak, their typical distance). A part speaks when enough of its marks moved alike, or by its edges; it agrees when either lies where T puts
    it: a cloth's fixed edge may be where it was while its middle hangs otherwise."""
    say, yes, far = set(), set(), []
    d, k = (_go(T, p) - q, _part(p, size)) if len(p) else (np.zeros((0, 2)), np.zeros(0, int))
    for i in np.unique(k):
        r = d[k == i]
        if len(r) > 400:
            r = r[:: len(r) // 400 + 1]
        c, m = _crowd(r, near)
        if m.sum() >= 5 and m.mean() >= 0.28:
            say.add(int(i))
            if np.linalg.norm(c) < near:
                yes.add(int(i))
                far.append(float(np.linalg.norm(c)))
    if len(e):
        off, k = ((_go(T, e[:, :2]) - e[:, :2]) * e[:, 2:4]).sum(1) - e[:, 4], _part(e[:, :2], size)
        for i in np.unique(k):
            m = off[k == i]
            if len(m) >= 3:
                say.add(int(i))
                if abs(np.median(m)) < near:
                    yes.add(int(i))
                    far.append(float(abs(np.median(m))))
    return yes, say, float(np.median(far)) if far else None


def _place(i):
    c, r = i % COLS, i // COLS
    return " ".join(w for w in ("upper" if r == 0 else "lower" if r == ROWS - 1 else "", "left" if c < 2 else "right" if c > 3 else "") if w) or "middle"


def _turned(h, size):
    """The 3 x 3 of a projector that is turned by h (three small angles). A usual lens is good enough: for a bump it hardly matters."""
    import cv2
    K = np.array([[0.75 * size[0], 0, size[0] / 2], [0, 0.75 * size[0], 1.2 * size[1]], [0, 0, 1.0]])
    return K @ cv2.Rodrigues(np.asarray(h, float))[0] @ np.linalg.inv(K)


def _better(h, model, p, q, e):
    """The numbers h of `model` (h -> 3 x 3) with which marks and edges together lie best; whatever does not go with the rest is left aside."""
    def off(h):
        T = model(h)
        return (_go(T, p) - q if len(p) else np.zeros((0, 2))), ((_go(T, e[:, :2]) - e[:, :2]) * e[:, 2:4]).sum(1) - e[:, 4] if len(e) else np.zeros(0)
    h = np.asarray(h, float)
    for _ in range(20):
        m, g = off(h)
        wm, wg = 1 / (1 + (np.linalg.norm(m, axis=1) / 2.0) ** 2), 2.0 / (1 + (g / 2.0) ** 2)
        r = np.concatenate([(m * wm[:, None]).ravel(), g * wg])
        J = np.empty((len(r), len(h)))
        for i in range(len(h)):
            d = h.copy()
            d[i] += 1e-6
            m2, g2 = off(d)
            J[:, i] = (np.concatenate([(m2 * wm[:, None]).ravel(), g2 * wg]) - r) / 1e-6
        A = J.T @ J
        step = np.linalg.solve(A + 1e-9 * np.diag(np.diag(A)) + 1e-12 * np.eye(len(h)), -J.T @ r)
        h = h + step
        if np.abs(step).max() < 1e-8:
            break
    return model(h)


def _free(size):
    """(any 3 x 3 -> eight numbers of like size, and back)."""
    s = np.diag([1.0 / size[0], 1.0 / size[0], 1.0])

    def numbers(T):
        h = s @ T @ np.linalg.inv(s)
        return (h / h[2, 2]).ravel()[:8]
    return numbers, lambda h: np.linalg.inv(s) @ np.append(h, 1.0).reshape(3, 3) @ s


def _best(T, p, q, e, size, near, rough):
    """(the movement that most parts of the picture agree with, `doubt`: [ROWS, COLS] projector px it may be off by in each part). Two answers are worked out: any 3 x 3 (eight
    numbers, which bend after a cloth that has moved by itself and go astray where nothing holds them), and a projector that was only turned (three). From a scan there is enough to
    hold the eight; from the coded squares the three are taken, and how far the two lie apart is doubt. So is how much the answer changes when one part of the picture is left out
    (the jackknife): where no marks are, a small change elsewhere swings it far."""
    f, (numbers, whole) = 0.75 * size[0], _free(size)
    starts = [_go(T, [(size[0] / 2, size[1] / 2)])[0] - np.array(size) / 2]
    d, k = q - p, _part(p, size)
    for i in np.unique(k):
        if (k == i).sum() >= 8:
            starts.append(_crowd(d[k == i][:400], near)[0])
    turn = lambda h: _turned(h, size)
    simple = max((_better((-dy / f, dx / f, 0.0), turn, p, q, e) for dx, dy in starts), key=lambda M: len(_parts(M, p, q, e, size, near)[0]))
    any_ = _better(numbers(T), whole, p, q, e)
    x, y = np.meshgrid((np.arange(COLS) + 0.5) * size[0] / COLS, (np.arange(ROWS) + 0.5) * size[1] / ROWS)
    g = np.stack([x.ravel(), y.ravel()], 1)
    out = simple if rough else any_
    start, model = ((-(_go(out, [np.array(size) / 2])[0] - np.array(size) / 2)[1] / f, (_go(out, [np.array(size) / 2])[0] - np.array(size) / 2)[0] / f, 0.0), turn) if rough else (numbers(out), whole)
    ke, at = _part(e[:, :2], size) if len(e) else np.zeros(0, int), _go(out, g)
    held = sorted(_parts(out, p, q, e, size, near)[0])
    swing = np.zeros(len(g))
    for i in held:
        M = _better(start, model, p[k != i], q[k != i], e[ke != i])
        swing += np.minimum(((_go(M, g) - at) ** 2).sum(1), 1e6)
    doubt = np.sqrt(swing * max(len(held) - 1, 1) / max(len(held), 1))
    if rough:
        doubt = np.hypot(doubt, np.linalg.norm(_go(simple, g) - _go(any_, g), axis=1))
    return out, np.nan_to_num(doubt, nan=999.0, posinf=999.0).reshape(ROWS, COLS)


def compare(old, new, rough=False):
    """Fit of two views (px, py, ok, white, black, size). rough: the new one comes from coded squares and not from a scan."""
    if tuple(old["size"]) != tuple(new["size"]):
        raise ValueError("the projector's picture has another size than when it was scanned: scan again")
    import cv2
    a, b = marks(old), marks(new)
    size, near = a.size, ROUGH if rough else STILL
    none = Fit(None, False, None, 0, 0, 0, 0, (), None)
    lines = edges(old, new)
    empty = np.zeros((0, 2))

    def judged(T, i, j, still, lines):
        p, q = (a.projector[i], b.projector[j]) if len(i) else (empty, empty)
        yes, say, typical = _parts(T, p, q, lines, size, near)
        good = np.linalg.norm(_go(T, p) - q, axis=1) < near if len(p) else np.zeros(0, bool)
        far = float(np.median(np.linalg.norm(a.photo[i][good] - b.photo[j][good], axis=1))) if good.sum() >= 5 else None
        loose = tuple(dict.fromkeys(_place(k) for k in sorted(say - yes)))
        return Fit(T, still, typical, len(yes), len(say), int(good.sum()), len(lines), loose, None if far is None else round(far, 1)), len(yes) >= FEW and len(yes) >= MOST * len(say)
    # first the simplest: everything rigid is where it was. A projector that moved moves all of it
    i, j = _guided(a, b, np.eye(3)) if min(len(a.photo), len(b.photo)) else (np.zeros(0, int),) * 2
    still, sure = judged(np.eye(3), i, j, True, lines)
    if sure:
        return still
    if min(len(a.photo), len(b.photo)) < AGREE:
        return none._replace(of=still.of, edges=len(lines))
    pairs = [(m[0].queryIdx, m[0].trainIdx) for m in cv2.BFMatcher().knnMatch(a.look, b.look, k=2) if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
    if len(pairs) < FIRST:
        return none._replace(of=still.of, edges=len(lines))
    i, j = np.array(pairs).T
    close = np.linalg.norm(a.projector[i] - b.projector[j], axis=1) < FAR * size[0]
    i, j = i[close], j[close]
    if len(i) < FIRST:
        return none._replace(of=still.of, edges=len(lines))
    T, good = _fitted(a.projector[i], b.projector[j])
    if T is None or good.sum() < FIRST:
        return none._replace(of=still.of, edges=len(lines))
    i, j = _guided(a, b, T)
    if len(i) < AGREE:
        return none._replace(of=still.of, edges=len(lines))
    T, good = _fitted(a.projector[i], b.projector[j])
    if T is None or good.sum() < AGREE or good.mean() < SHARE:
        return none._replace(of=still.of, marks=int(good.sum()), edges=len(lines))
    lines = edges(old, new, T)
    T, doubt = _best(T, a.projector[i], b.projector[j], lines, size, near, rough)
    T = T / T[2, 2]
    fit, sure = judged(T, i, j, False, lines)
    fit = fit._replace(unsure=round(float(np.percentile(doubt, 75)), 1), doubt=doubt.round(1))
    # half of the parts are enough when hardly any is where it was: then only how far is open, not whether
    sure = sure or (fit.agree >= FEW and 2 * fit.agree >= fit.of and still.agree <= fit.agree / 3)
    c = _go(T, [(0, 0), (size[0], 0), size, (0, size[1])])
    if not sure or not np.isfinite(c).all() or not 0.6 < _area(c) / (size[0] * size[1]) < 1.6:
        return fit._replace(turn=None)
    return fit


def _go(T, p):
    q = np.c_[np.asarray(p, float), np.ones(len(p))] @ np.asarray(T, float).T
    return q[:, :2] / q[:, 2:]


def _area(q):
    x, y = np.asarray(q).T
    return 0.5 * abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1)))


def moved(turn, size):
    """dict(typical, worst: projector px over the picture, dx, dy: the middle movement of the places, way: where the PICTURE now lies beside its place, like "right and up").
    A spot of the wall that is reached from further left than before is lit by what belongs further right: the picture lies too far right."""
    x, y = np.meshgrid(np.linspace(0.03, 0.97, 9) * size[0], np.linspace(0.03, 0.97, 7) * size[1])
    p = np.stack([x.ravel(), y.ravel()], 1)
    d = _go(turn, p) - p
    far = np.linalg.norm(d, axis=1)
    dx, dy = np.median(d, axis=0)
    way = [n for n, on in (("left" if dx > 0 else "right", abs(dx) > max(1.0, 0.4 * abs(dy))), ("up" if dy > 0 else "down", abs(dy) > max(1.0, 0.4 * abs(dx)))) if on]
    return dict(typical=round(float(np.median(far)), 1), worst=round(float(far.max()), 1), dx=round(float(dx), 1), dy=round(float(dy), 1), way=" and ".join(way))


def projector_view(scan, wide=WIDE):
    """(light: float32 (h, w), 0..1 on a logarithmic scale; known: bool (h, w)): what each projector pixel lights, as a scan knows it. The webcam's place does not show."""
    import cv2
    W, H = scan["size"]
    k = W / float(wide)
    w, h = int(wide), int(round(H / k))
    ok = scan["ok"]
    i, j = np.floor(scan["px"][ok] / k).astype(int), np.floor(scan["py"][ok] / k).astype(int)
    m = (i >= 0) & (j >= 0) & (i < w) & (j < h)
    at, light = j[m] * w + i[m], np.maximum(np.asarray(scan["white"], np.float32) - scan["black"], 0)[ok][m]
    soft = lambda v: cv2.GaussianBlur(np.bincount(at, v, w * h).reshape(h, w).astype(np.float32), (0, 0), 1.2)
    total, n = soft(light), soft(np.ones(len(at)))
    known = n > 0.05
    a = np.where(known, np.log1p(total / np.maximum(n, 1e-3)), 0)
    top = float(np.percentile(a[known], 99)) if known.any() else 1.0
    return np.clip(a / max(top, 1e-3), 0, 1).astype(np.float32), known


def check(cam, scan, average=None):
    """Three pictures: dark, even grey, coded squares. dict(moved: bool or None (cannot tell), who: nothing | projector | camera | both | unknown, turn, typical, worst, way, agree, of, parts,
    webcam: photo px, view: what was seen now (never kept), words)."""
    from . import light as L, markers as MK
    size = tuple(cam.light.size)
    if size != tuple(scan["size"]):
        raise ValueError("the projector's picture has another size than when it was scanned: scan again")
    n = average or max(cam.average, 5)
    dark = cam.photo(L.flat(size, 0), n)
    even = cam.photo(L.flat(size, MK.LEVEL), n)
    coded = cam.photo(MK.pattern(size, "large"), n)
    cam.light.black()
    return answer(scan, dark, even, coded, size)


def answer(scan, dark, even, coded, size):
    """What `check` says, from its three photos: dict(moved: bool or None (cannot be told), who: nothing | projector | camera | both | unknown, turn: only when it is sure enough to put
    the picture back, typical, worst, way, agree, of: parts of the picture, marks, edges, loose, webcam: photo px, view: what was seen now, read: the coded squares, words)."""
    from . import markers as MK
    out = dict(moved=None, who="unknown", turn=None, typical=None, worst=None, way="", agree=0, of=0, marks=0, edges=0, loose=(), webcam=None, unsure=None, doubt=None, view=None, read=None)
    img = np.clip(np.rint(coded), 0, 255).astype(np.uint8)
    try:
        got = MK.grown(MK.read(img, size), img)
    except MK.NoMatch as ex:
        return dict(out, words=f"The coded squares could not be read. {ex}")
    v = MK.view(got, img)
    if v["ok"].shape != even.shape:
        import cv2
        even, dark = (cv2.resize(a, v["ok"].shape[::-1], interpolation=cv2.INTER_AREA) for a in (even, dark))
    v.update(white=even, black=dark)
    out.update(view=v, read=got)
    if scan is None:
        return dict(out, words="There is no scan of this room yet, so whether the map fits cannot be told.")
    return dict(out, **told(compare(scan, v, True), size, even.shape[1]))


def doubt_at(doubt, points, size):
    """projector px by which the answer may be off at these places of the old picture."""
    import cv2
    p = np.asarray(points, np.float32).reshape(-1, 2)
    x, y = np.clip(p[:, 0] / size[0] * COLS - 0.5, 0, COLS - 1), np.clip(p[:, 1] / size[1] * ROWS - 0.5, 0, ROWS - 1)
    return cv2.remap(np.asarray(doubt, np.float32), x[None].astype(np.float32), y[None].astype(np.float32), cv2.INTER_LINEAR)[0]


def vague(doubt):
    """The parts of the picture for which the answer is not sure, in words: ["upper left", ...]; the least sure first."""
    d = np.asarray(doubt).ravel()
    return list(dict.fromkeys(_place(int(i)) for i in np.argsort(-d) if d[i] > EXACT))


def told(f, size, wide, rough=True):
    """A Fit in words and numbers. rough: it came from three stills; then `turn` is given only when it is sure over most of the picture. From a scan it is always given, with `doubt`."""
    out = dict(agree=f.agree, of=f.of, marks=f.marks, edges=f.edges, loose=f.loose, webcam=f.webcam, unsure=f.unsure, doubt=None if f.doubt is None else np.asarray(f.doubt).tolist())
    if f.turn is None:
        return dict(out, moved=None, who="unknown", turn=None, words="Too little of the room was found again to say whether the picture still fits.")
    webcam = f.webcam is not None and f.webcam > max(1.5, 0.003 * wide)
    if f.still:
        d = max(f.typical or 0.0, 1.0)
        own = f" Only something soft or loose has moved by itself ({' and '.join(f.loose[:2])})." if f.loose else ""
        return dict(out, moved=False, who="camera" if webcam else "nothing", turn=None, typical=round(d, 1), worst=None, way="",
                    words=f"The picture lies where it belongs, to about {d:.0f} pixel{'s' if round(d) != 1 else ''}." + own)
    d = moved(f.turn, size)
    sure = f.unsure <= EXACT or not rough
    where = vague(f.doubt) if f.doubt is not None else []
    known = "It can be put back." if not where else f"How to put it back is not sure at the {', '.join(where[:3])}; elsewhere it is."
    return dict(out, moved=True, who="both" if webcam else "projector", turn=f.turn.tolist() if sure else None, **{k: d[k] for k in ("typical", "worst", "way")},
                words=f"The picture lies about {d['typical']:.0f} projector pixels too far {d['way'] or 'aside'}. " + (known if sure else "How exactly to put it back, only a scan can tell."))


def check(cam, scan, average=None):
    """Three pictures: dark, even grey, coded squares; and what they say (`answer`)."""
    from . import light as L, markers as MK
    size = tuple(cam.light.size)
    if scan is not None and size != tuple(scan["size"]):
        raise ValueError("the projector's picture has another size than when it was scanned: scan again")
    n = average or max(cam.average, 5)
    a = [cam.photo(p, n) for p in (L.flat(size, 0), L.flat(size, MK.LEVEL), MK.pattern(size, "large"))]
    cam.light.black()
    return answer(scan, *a, size)
