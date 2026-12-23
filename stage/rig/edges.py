"""Does the picture sit on the object? Our light against the real object's own edges, in photos. No truth is needed, so the same
measure works in the simulated room and, one day, with a webcam.

For each flat four-sided face two photos are compared: one under even light, where the face's own four edges show, and one where a
rectangle INSET from each side is lit on that face alone. (Lighting the whole face would not do: light that lands past an outer
edge falls on the wall, where nobody can tell how far off it is.) The four real edges, found to a part of a photo pixel, say where
each place of the face is; the lit rectangle's edges then say where our picture put it.

`face_off` returns how far the rectangle's corners lie from where they belong, as a share of the face, and the caller turns that into
projector pixels or millimetres. A face whose edges do not show clearly on all four sides is left out, and counted."""
import numpy as np

INSET = 0.15                   # of the face, from each side
REACH = 0.4                    # how far across an edge is looked, as a share of the inset's width in the photo
LEAST = 5.0                    # grey levels a step must have to count


def _rows(img, at, way, reach, n=81):
    """The picture along lines through `at` in the direction `way`: (samples [places, n], their distances)."""
    import cv2
    s = np.linspace(-1, 1, n)[None] * np.asarray(reach, float).reshape(-1, 1)
    p = at[:, None] + way[:, None] * s[..., None] - 0.5
    return cv2.remap(np.asarray(img, np.float32), p[..., 0].astype(np.float32), p[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).astype(float), s


def step(row, s, least=LEAST):
    """Where a row steps from one level to another: half way between the levels to both sides of its steepest place. nan when it has
    no clear step."""
    d = np.convolve(np.diff(row), np.ones(3) / 3, "same")
    i = int(np.abs(d).argmax())
    n = len(row)
    if not n * 0.12 < i < n * 0.88:
        return np.nan
    k = max(3, n // 10)
    a, b = np.median(row[max(0, i - 2 * k):max(1, i - k // 2)]), np.median(row[i + 1 + k // 2:i + 1 + 2 * k])
    if abs(b - a) < least:
        return np.nan
    v = (row - (a + b) / 2) * np.sign(b - a)
    c = np.nonzero((v[:-1] < 0) & (v[1:] >= 0))[0]
    if not len(c):
        return np.nan
    j = c[np.abs(c - i).argmin()]
    return float(s[j] - v[j] / (v[j + 1] - v[j]) * (s[j + 1] - s[j])) if abs(j - i) <= k else np.nan


def _side(img, a, b, reach):
    """The straight line (n, c: n . x = c) of the edge near the line a - b in the photo, or None where it does not show."""
    e = b - a
    ln = float(np.linalg.norm(e))
    if ln < 12:
        return None
    way = np.array([-e[1], e[0]]) / ln
    t = np.linspace(0.14, 0.86, max(10, int(ln / 3)))[:, None]
    at = a + e * t
    rows, s = _rows(img, at, np.repeat(way[None], len(at), 0), np.full(len(at), reach))
    off = np.array([step(r, q) for r, q in zip(rows, s)])
    ok = np.isfinite(off)
    if ok.sum() < 0.5 * len(at):
        return None
    p, w = at[ok] + way * off[ok, None], np.ones(int(ok.sum()))
    for _ in range(8):                                          # a straight line, places far beside it counting less
        m = (p * w[:, None]).sum(0) / w.sum()
        n = np.linalg.svd((p - m) * np.sqrt(w)[:, None], full_matrices=False)[2][1]
        r = np.abs((p - m) @ n)
        w = 1 / np.maximum(1, r / max(1.5 * np.median(r), 0.05)) ** 2
    if np.median(r) > 0.6:
        return None
    return n, float(n @ m)


def _meet(p, q):
    return np.linalg.solve(np.array([p[0], q[0]]), np.array([p[1], q[1]]))


def corners(img, guess, reach):
    """The four corners (top left, top right, bottom right, bottom left) of a four-sided thing whose edges are near `guess`, from the
    four edges the photo shows; None when one of them does not show."""
    guess = np.asarray(guess, float)
    lines = [_side(img, guess[k], guess[(k + 1) % 4], reach) for k in range(4)]
    if any(v is None for v in lines):
        return None
    try:
        return np.array([_meet(lines[(k + 3) % 4], lines[k]) for k in range(4)])
    except np.linalg.LinAlgError:
        return None


def face_off(even, lit, guess, inset=INSET):
    """(4, 2): how far each corner of the lit rectangle lies from where it belongs, across and down, as shares of the face; None when
    the face or the light cannot be made out. `even`: the photo under even light. `lit`: with the inset rectangle on this face.
    `guess`: the face's corners in the photo, good to a few pixels (straightened photos and places)."""
    import cv2
    guess = np.asarray(guess, np.float32)
    unit = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], np.float32)
    H = cv2.getPerspectiveTransform(unit, guess)
    small = inset + (1 - 2 * inset) * unit
    want = cv2.perspectiveTransform(small[None], H)[0]
    reach = REACH * float(np.linalg.norm(want - guess, axis=1).min())
    if reach < 2.0:
        return None
    real, ours = corners(even, guess, reach), corners(lit, want, reach)
    if real is None or ours is None:
        return None
    back = cv2.getPerspectiveTransform(real.astype(np.float32), unit)
    return cv2.perspectiveTransform(ours.astype(np.float32)[None], back)[0].astype(float) - small


def card(inset=INSET, size=(640, 640)):
    """The picture that a face shows for this: white inside the inset, black round it."""
    w, h = size
    y, x = np.mgrid[0:h, 0:w]
    u, v = (x + 0.5) / w, (y + 0.5) / h
    on = np.clip((np.minimum(np.minimum(u, 1 - u) * w, np.minimum(v, 1 - v) * h) - inset * w) + 0.5, 0, 1) if w == h else (
        (np.minimum(u, 1 - u) >= inset) & (np.minimum(v, 1 - v) >= inset)).astype(float)
    return np.repeat((on * 255).round().astype(np.uint8)[..., None], 3, 2)
