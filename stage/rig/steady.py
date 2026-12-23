"""Is the room at the end of a measurement the one it was at the start? Three things are told apart, because only two of them harm:

    light     the whole picture is a little brighter or darker: a lamp that dims itself, a camera that adjusts itself. The stripes
              are read against their own inverse, taken a moment later, so a scan bears that
    shift     the picture sits elsewhere in the photo: the camera or the projector was moved
    changed   something in a part of the picture is another than before: a person, a leaf, a curtain, a lamp in a corner

Judged on averages of small blocks, so the edge of a leaf against the wall does not count as a change by itself."""
import numpy as np

from .capture import BLOCK, MOVED, blocks

SHIFT = 0.35                   # photo px (the blocks see no less, and a scan can not be better than the camera's place)
CHANGED = 0.02                 # share of the lit blocks
DIM, BRIGHT = 0.6, 1.6         # beyond this it is another light altogether, not a drift


def _shift(a, b):
    """How far the picture b sits from a, in photo px. By aligning the two photos on all their edges, whatever their brightness: on a smooth
    wall the border of the projector's light is all there is to go by. (0, 0) when they cannot be aligned at all."""
    import cv2
    a, b = (cv2.GaussianBlur(np.asarray(g, np.float32), (0, 0), 1.5) for g in (a, b))
    M = np.eye(2, 3, dtype=np.float32)
    try:
        _, M = cv2.findTransformECC(a, b, M, cv2.MOTION_TRANSLATION, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), None, 1)
    except cv2.error:
        return 0.0, 0.0
    return float(M[0, 2]), float(M[1, 2])


def wander(photos, times, whites, reference):
    """The photos with the camera's own creep taken out, and how far it went: (photos, (dx, dy) of the first beside the last, in photo px).

    A webcam's picture wanders while it warms up: on a real one by 0.2 px a minute for many minutes, which is as much as a scan is good for. It
    is measured on the way: `whites` are [(time, photo)] of the same white picture (a stripe picture and its inverse added up are one), compared
    with `reference`; a smooth line through them says where each photo belongs."""
    import cv2
    at = np.array([t for t, _ in whites], float)
    s = np.array([_shift(reference, w) for _, w in whites])
    if len(at) < 4:
        return photos, (0.0, 0.0)
    mid, wide = at.mean(), max(np.ptp(at), 1e-6)
    x = (at - mid) / wide
    fits = []
    for k in (0, 1):
        w = np.ones(len(x))
        for _ in range(8):                                              # one spoiled pair does not bend the line
            c = np.polyfit(x, s[:, k], 2, w=w)
            r = np.abs(np.polyval(c, x) - s[:, k])
            w = 1.0 / np.maximum(r, 0.02)
        fits.append(c)
    where = lambda t: np.array([np.polyval(c, (t - mid) / wide) for c in fits])
    first = where(min(times))
    # creep is slow and smooth and ends where the last photo is; a knock is a step: that is for `compare` to find, and never smoothed over
    off = np.hypot(*(np.array([where(t) for t in at]) - s).T)
    if np.mean(off > 0.2) > 0.12 or np.hypot(*where(max(times))) > 0.25:
        return photos, (0.0, 0.0)
    if max(np.abs(where(t)).max() for t in times) < 0.06 or np.hypot(*first) > 6.0:
        return photos, (0.0, 0.0)                                       # nothing to speak of, or a knock and no creep
    out = []
    for p, t in zip(photos, times):
        dx, dy = where(t)
        out.append(cv2.warpAffine(p, np.float32([[1, 0, -dx], [0, 1, -dy]]), (p.shape[1], p.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32))
    return out, (float(first[0]), float(first[1]))


def compare(before, after, lit):
    """dict(light: factor, shift: photo px, dx, dy, changed: share of lit blocks, where: words, ok, words). Two grey photos of the same
    projected picture; `lit` marks where the projector's light falls."""
    import cv2
    dx, dy = _shift(before, after)
    far = float(np.hypot(dx, dy))
    moved_back = after
    if 0.05 < far < 20:
        moved_back = cv2.warpAffine(after.astype(np.float32), np.float32([[1, 0, -dx], [0, 1, -dy]]), after.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
    a, b, on = blocks(before), blocks(moved_back), blocks(lit.astype(np.float32)) > 0.8
    bright = on & (a > 15)
    if bright.sum() < 8:
        return dict(light=1.0, shift=far, dx=dx, dy=dy, changed=0.0, where="", ok=False, words="too little light to compare")
    light = float(np.median((b / np.maximum(a, 1))[bright]))
    # bands of a projector's colour wheel change whole rows of the photo a little: not a change of the room
    ratio = np.where(bright, b / np.maximum(a * light, 1), np.nan)
    rows = bright.sum(1) > 3
    band = np.ones((len(a), 1))
    band[rows] = np.clip(np.nanmedian(ratio[rows], axis=1, keepdims=True), 0.93, 1.07)
    off = np.abs(b - a * light * band) > np.maximum(MOVED, 0.08 * a * light)
    changed = float(off[on].mean())
    ys, xs = np.nonzero(off & on)
    where = ""
    if len(xs):
        x, y = np.median(xs) / a.shape[1], np.median(ys) / a.shape[0]
        where = ("top " if y < 1 / 3 else "bottom " if y > 2 / 3 else "") + ("left" if x < 1 / 3 else "right" if x > 2 / 3 else "middle")
    words = []
    if far > SHIFT:
        words.append(f"the camera or the projector moved ({far:.1f} photo pixels)")
    if changed >= CHANGED:
        words.append(f"something changed in {changed:.0%} of the picture, mostly at the {where} of the photo")
    if not DIM < light < BRIGHT:
        words.append(f"the light is another one ({light:.0%} of what it was)")
    ok = not words
    if ok and abs(light - 1) > 0.03:
        words.append(f"the light drifted to {light:.0%}, which does no harm")
    return dict(light=round(light, 4), shift=round(far, 3), dx=round(dx, 3), dy=round(dy, 3), changed=round(changed, 4), where=where, ok=ok, words=" and ".join(words))


__all__ = ["BLOCK", "compare"]
