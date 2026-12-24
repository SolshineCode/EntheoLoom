"""Does the picture still lie where it belongs? Three still pictures say it, also when webcam AND projector were moved.

The room's own marks (wood, cloth, leaves, a socket, a crack) are found again in the photo of now, wherever the webcam stands. The old scan says which projector pixel lit
each mark THEN; a still picture of coded squares (stage.rig.markers) says which one lights it NOW. The difference is the projector's movement alone: the webcam's place
drops out, and so does the depth of the room. Many marks that agree give the one smooth change of the picture that puts every old mapping back (`turn`).

    check(cam, scan)           the three pictures (dark, even grey, coded squares) and the answer, as a dict
    compare(old, new)          Fit of two views; a view is a scan, or a photo of the coded squares
    moved(turn, size)          how far that is, in projector px, and which way
    projector_view(scan)       the room as the PROJECTOR sees it: the picture on which a person sees at once whether the map fits

On five scans of one real room, made on two days, the marks gave 0.4 px for the two pairs in which nothing had moved, and agreed with each other to about 1.5 px over three
scans when things had (5 to 9 at the corners after a move of 26). With three stills instead of a scan (worked out from those scans, not yet photographed) the answer lay within 1 px of
the scan's for small moves and 5 px, 18 at a corner, after the large one: put back, then check again. Laying two such views over each other by their light alone was off by 3
to 4 px on the unmoved pairs while calling itself 0.96 sure: not used.

A bare room without marks gives no answer, and says so. Ordinary arithmetic on pictures: no network, no model, no account."""
from typing import NamedTuple

import numpy as np

AGREE, PARTS = 40, 7           # marks that must agree, and how many of the 24 parts of the picture they must lie in
SHARE = 0.30                   # of the pairs: fewer is chance
FIRST = 12                     # agreeing marks that are enough to look again more closely
FAR = 0.17                     # of the picture's width: further it is not looked for
STILL = 2.0                    # projector px: less than this is the error of the measurement
WIDE = 960                     # px across a projector's view


class Marks(NamedTuple):
    photo: object              # (n, 2) places in the photo
    projector: object          # (n, 2) the projector px that light them
    look: object               # (n, 128)
    size: tuple                # the projector's


class Fit(NamedTuple):
    turn: object               # 3 x 3 in projector px, old places -> new ones; None when there is no sure answer
    agree: int                 # marks
    of: int
    parts: int                 # of 24
    off: float                 # projector px the agreeing marks lie beside it, typically
    webcam: object             # photo px the marks moved in the photo, typically: the webcam's own movement mostly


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


def compare(old, new):
    """Fit of two views, or of their Marks."""
    import cv2
    a, b = (v if isinstance(v, Marks) else marks(v) for v in (old, new))
    if a.size != b.size:
        raise ValueError("the projector's picture has another size than when it was scanned: scan again")
    if min(len(a.photo), len(b.photo)) < AGREE:
        return Fit(None, 0, min(len(a.photo), len(b.photo)), 0, 0.0, None)
    pairs = [(m[0].queryIdx, m[0].trainIdx) for m in cv2.BFMatcher().knnMatch(a.look, b.look, k=2) if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
    if len(pairs) < AGREE:
        return Fit(None, 0, len(pairs), 0, 0.0, None)
    i, j = np.array(pairs).T
    w, h = a.size
    near = np.linalg.norm(a.projector[i] - b.projector[j], axis=1) < FAR * w
    i, j = i[near], j[near]
    p, q = a.projector[i], b.projector[j]
    if len(p) < AGREE:
        return Fit(None, 0, len(p), 0, 0.0, None)
    H, good = _fitted(p, q)
    if good.sum() >= FIRST:
        i, j = _guided(a, b, H)
        p, q = a.projector[i], b.projector[j]
        H, good = _fitted(p, q) if len(p) >= AGREE else (None, good)
    if H is None or len(good) != len(p):
        return Fit(None, 0, len(p), 0, 0.0, None)
    parts = len(np.unique((p[good] / (w / 6.0, h / 4.0)).astype(int), axis=0))
    off = float(np.median(np.linalg.norm(_go(H, p[good]) - q[good], axis=1))) if good.any() else 0.0
    c = _go(H, [(0, 0), (w, 0), (w, h), (0, h)])
    sane = np.isfinite(c).all() and 0.6 < _area(c) / (w * h) < 1.6
    sure = good.sum() >= AGREE and good.mean() >= SHARE and parts >= PARTS and sane
    far = float(np.median(np.linalg.norm(a.photo[i][good] - b.photo[j][good], axis=1))) if good.any() else None
    return Fit((H / H[2, 2]) if sure else None, int(good.sum()), len(p), parts, round(off, 2), None if far is None else round(far, 1))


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
    """What `check` says, from its three photos; `read`: the coded squares that were found (a stage.rig.markers.Reading), or None."""
    from . import markers as MK
    out = dict(moved=None, who="unknown", turn=None, typical=None, worst=None, way="", agree=0, of=0, parts=0, webcam=None, view=None, read=None)
    img = np.clip(np.rint(coded), 0, 255).astype(np.uint8)
    try:
        got = MK.read(img, size)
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
    f = compare(scan, v)
    out.update(agree=f.agree, of=f.of, parts=f.parts, webcam=f.webcam)
    if f.turn is None:
        return dict(out, words="Too few of the room's own marks were found again to say whether the picture still fits. Look at the wall, or scan again.")
    d = moved(f.turn, size)
    out.update({k: d[k] for k in ("typical", "worst", "way")})
    webcam = f.webcam > max(1.5, 0.003 * even.shape[1])
    if d["typical"] <= STILL:
        return dict(out, moved=False, who="camera" if webcam else "nothing",
                    words=f"The picture lies where it belongs, to about {max(d['typical'], 1.0):.0f} pixel{'s' if round(max(d['typical'], 1.0)) != 1 else ''}." + (" The webcam has moved; that alone changes nothing on the wall." if webcam else ""))
    return dict(out, moved=True, who="both" if webcam else "projector", turn=f.turn.tolist(),
                words=f"The picture lies about {d['typical']:.0f} projector pixels too far {d['way'] or 'aside'}, {d['worst']:.0f} at the worst. It can be put back.")
