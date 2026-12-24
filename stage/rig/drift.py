"""Has anything moved since the scan? Three pictures (dark, white, a field of dots) instead of forty, and a correction.

The scan knows, for every spot the camera sees, which projector pixel lit it THEN. A dot shown now at projector pixel p is
seen on some spot; the scan says that spot used to be lit by q. If nothing moved, q = p. If the projector moved, a mapping
that is to stay on the same spots of the wall must send what it sent to q to p instead. That is one smooth change of the
projector's picture (a perspective), so it corrects every surface at once, also those made by hand.

If the CAMERA moved, the dots seem to have moved too, though the picture on the wall is where it was. The room's own look
(what the camera sees with the projector dark, and stains or posters in the white picture) tells the two apart: it moves with
the camera only. What the camera's movement does not explain may be the projector's, or only near things that shift more than far ones. Then, and when there is too little to see, `who` is
"unknown" and the words say what to look at. stage.rig.picture answers it properly wherever the room has marks of its own; this is for bare walls."""
import numpy as np

from . import light as L
from . import metrics as M
from .lens import straight
from .room import Stop

COLS, ROWS = 15, 9
ALIKE = 0.5                    # the room's details must match this well (of 1) before they say who moved
STILL = 0.6                    # projector px: less is measuring noise
FAR = 0.35                     # a dot may move this share of the way to its neighbour and still be told from it


def dot_field(size):
    """(picture, dot places in projector pixels)."""
    img, at = L.dots(size, COLS, ROWS)
    return img, at * np.array(size, float)


def _near(scan, p, reach=9.0):
    """Photo places (n, 2) that a projector pixel lit in the scan; nan where the scan does not know."""
    ys, xs = np.nonzero(scan["ok"])
    q = np.stack([scan["px"][ys, xs], scan["py"][ys, xs]], 1)
    out = np.full((len(p), 2), np.nan)
    for i, v in enumerate(p):
        k = np.nonzero((np.abs(q - v) < reach).all(axis=1))[0]
        if len(k) < 12:
            continue
        d = q[k] - v
        A = np.hstack([d, np.ones((len(k), 1))])
        c = np.stack([xs[k] + 0.5, ys[k] + 0.5], 1)
        if np.linalg.matrix_rank(A) == 3 and np.abs(d.mean(0)).max() < 0.5 * reach:
            out[i] = np.linalg.lstsq(A, c, rcond=None)[0][2]
    return out


def _then(scan, c, reach=4):
    """The projector pixel that lit photo places in the scan (a plane through the trusted pixels round each); nan if unknown."""
    h, w = scan["ok"].shape
    out = np.full((len(c), 2), np.nan)
    for i, (x, y) in enumerate(c):
        if not np.isfinite(x) or not (reach < x < w - reach and reach < y < h - reach):
            continue
        ys, xs = np.mgrid[int(y) - reach:int(y) + reach + 1, int(x) - reach:int(x) + reach + 1]
        ok = scan["ok"][ys, xs]
        if ok.sum() < 0.6 * ok.size:
            continue
        A = np.stack([xs[ok] + 0.5 - x, ys[ok] + 0.5 - y, np.ones(ok.sum())], 1)
        q = np.stack([scan["px"][ys, xs][ok], scan["py"][ys, xs][ok]], 1).astype(float)
        fit, *_ = np.linalg.lstsq(A, q, rcond=None)
        if np.abs(A @ fit - q).max() < 4.0:                         # not across an edge
            out[i] = fit[2]
    return out


def camera_shift(old, new, lit, reach=40):
    """(dx, dy, sure): how the room's own look moved between two photos, from its details; `lit` marks where the projector's
    picture is, whose brightness changes for other reasons. `sure` is how alike the details are at that shift, 0 to 1: noise
    alone gives next to nothing."""
    import cv2
    keep = cv2.erode((~lit).astype(np.uint8), np.ones((25, 25), np.uint8)).astype(np.float32)
    if keep.mean() < 0.05:
        return 0.0, 0.0, 0.0

    def detail(p):
        p = cv2.GaussianBlur(p.astype(np.float32), (0, 0), 1.5)
        even = cv2.GaussianBlur(p * keep, (0, 0), 25) / np.maximum(cv2.GaussianBlur(keep, (0, 0), 25), 1e-3)
        return (p - even) * keep
    a, b = detail(old), detail(new)
    h, w = a.shape
    m = reach + 1
    inner = keep.copy()
    inner[:m], inner[-m:], inner[:, :m], inner[:, -m:] = 0, 0, 0, 0
    # for every shift: a's details inside against b's there, over the same pixels each time (sums by Fourier transform)
    fa, fb, fk, fb2 = (np.fft.rfft2(v) for v in (a * inner, b, inner, b * b))
    dot = np.fft.irfft2(np.conj(fa) * fb, (h, w))
    power = np.fft.irfft2(np.conj(fk) * fb2, (h, w))
    own = float((a * inner * a).sum())
    if own <= 0:
        return 0.0, 0.0, 0.0
    alike = dot / np.sqrt(np.maximum(power, 1e-6) * own)
    alike = np.roll(alike, (reach, reach), axis=(0, 1))[:2 * reach + 1, :2 * reach + 1]
    y, x = np.unravel_index(alike.argmax(), alike.shape)

    def fine(l, c, r):
        d = l - 2 * c + r
        return 0.0 if abs(d) < 1e-9 else float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
    dx = fine(alike[y, x - 1], alike[y, x], alike[y, x + 1]) if 0 < x < 2 * reach else 0.0
    dy = fine(alike[y - 1, x], alike[y, x], alike[y + 1, x]) if 0 < y < 2 * reach else 0.0
    return float(x - reach + dx), float(y - reach + dy), float(max(alike[y, x], 0.0))


def check(cam, scan, average=None):
    """dict(moved, typical, worst, found, of, who, turn, left, words, dots). `turn` (3 x 3 or None) carries projector places of
    old mappings to where they belong now; `left` is what it does not explain, in projector pixels."""
    import cv2
    size = cam.light.size
    if tuple(size) != tuple(scan["size"]):
        raise ValueError("the projector's picture has another size than when it was scanned: scan again")
    average = average or max(cam.average, 6)
    dark = cam.photo(L.flat(size, 0), average)
    if dark.shape != scan["ok"].shape:
        raise ValueError("the camera's picture has another size than when it was scanned: scan again")
    img, at = dot_field(size)
    photo = cam.photo(img, average)
    cam.light.black()
    want = _near(scan, at)
    known = np.isfinite(want[:, 0])
    if known.sum() < 12:
        raise Stop("unusable", "the old scan covers too little of the picture for a quick check: scan again")
    gap = np.median([np.linalg.norm(want[i] - want[i + 1]) for i in range(len(at) - 1) if known[i] and known[i + 1] and (i + 1) % COLS])
    seen = np.full((len(at), 2), np.nan)
    seen[known] = M.find_dots(photo, dark, want[known], 0.48 * gap)
    then = _then(scan, seen)
    ok = np.isfinite(then[:, 0])
    out = dict(found=int(ok.sum()), of=int(known.sum()), moved=False, turn=None, left=None, who="", typical=None, worst=None,
               dots=[[*map(float, at[i]), *map(float, then[i])] for i in np.nonzero(ok)[0]])
    gone = np.linalg.norm(seen - want, axis=1)
    if ok.sum() < max(10, 0.5 * known.sum()) or np.nanmedian(gone) > FAR * gap:
        return dict(out, moved=True, who="unknown", words="Things have moved too far for a quick correction, or something is in the way. Scan again.")
    d = np.linalg.norm(at[ok] - then[ok], axis=1)
    out.update(typical=round(float(np.median(d)), 2), worst=round(float(np.percentile(d, 95)), 2))
    if out["typical"] < STILL:
        return dict(out, who="nothing", words=f"Nothing has moved: the picture is within {max(out['typical'], 0.1):.1f} pixels of where it was.")
    H, _ = cv2.findHomography(then[ok], at[ok], cv2.RANSAC, 1.5)
    if H is None:
        return dict(out, moved=True, who="unknown", words="The picture has moved in a way that cannot be corrected. Scan again.")
    lit = scan["white"] - scan["black"] >= 6.0
    dx, dy, sure = camera_shift(scan["black"], dark, lit | (photo - dark > 6.0))
    left = np.linalg.norm(cv2.perspectiveTransform(then[ok][:, None], H)[:, 0] - at[ok], axis=1)
    out.update(moved=True, turn=H.tolist(), room=[round(dx, 2), round(dy, 2), round(sure, 2)], left=round(float(np.median(left)), 2))
    shift, dots = float(np.hypot(dx, dy)), float(np.nanmedian(gone[ok]))
    by = f"about {out['typical']:.1f} pixels, {out['worst']:.1f} at the worst"
    # what is left of the dots' movement once the webcam's own is taken out is the projector's: a webcam that moved is no proof that the projector did not
    rest = float(np.nanmedian(np.linalg.norm(seen[ok] - want[ok] - (dx, dy), axis=1)))
    out["rest"] = round(rest, 2)
    if sure > ALIKE and shift > 0.3 * dots and rest > max(0.3 * dots, 0.6):
        return dict(out, who="unknown", turn=None, words="The webcam has moved, and perhaps the projector's picture as well: the webcam cannot tell. Look at the wall. Scan again if the picture is beside its places.")
    if sure > ALIKE and shift > 0.5 * dots:
        return dict(out, who="camera", turn=None, words=f"Only the webcam seems to have moved ({by} as the webcam sees it), which does not change the picture on the wall. "
                                                        "Scan again before the next automatic change.")
    if sure > ALIKE and shift < 0.3 * dots:
        return dict(out, who="projector", words=f"The projector's picture has moved by {by}. It can be put back.")
    return dict(out, who="unknown", words=f"Something has moved by {by}, but the webcam cannot tell whether that was the projector or the webcam itself. Look at the "
                                          "wall: if the picture no longer fits, put it back; if it still fits, leave it.")


EDGE = 1.5                     # projector px: what ends this near the picture's edge ends there


def moved_places(points, turn, size):
    """Projector places carried by `turn`. What ended at the edge of the picture (or beyond it) goes on ending there: a wall reaches as far as the light does, wherever that is."""
    a = np.asarray(points, float).reshape(-1, 2)
    q = np.hstack([a, np.ones((len(a), 1))]) @ np.asarray(turn, float).T
    q = q[:, :2] / q[:, 2:]
    for k, most in enumerate(size):
        low, high = a[:, k] <= EDGE, a[:, k] >= most - EDGE
        q[low, k], q[high, k] = np.minimum(a[low, k], 0.0), np.maximum(a[high, k], float(most))
    return q


def turned(surface, turn, size):
    """A surface moved by `turn`: every field that holds projector places (stage.mapping.surfaces.PLACES), so its corners, mask, free cut-out with its holes, both grids and what
    the scan had found. None when it would leave the projector's reach."""
    import json

    from stage.mapping import cutout as K
    from stage.mapping import measured as MS
    from stage.mapping import surfaces as S
    from stage.mapping import warp as W
    from stage.mapping import warp_layers as L
    s = json.loads(json.dumps(surface))
    old = S.clean_surface(s, size, strict=True)

    def grid(corners, key):
        """The grid's points for the new corners, so that each lands where it must; what lies on top stays on top. None when it cannot."""
        px = W.points_px(dict(old, warp=old[key]))
        if px is None:
            return None
        q = np.hstack([moved_places(px, turn, size), np.ones((len(px), 1))]) @ np.linalg.inv(np.array(S.homography(W.UNIT, corners))).T
        return (q[:, :2] / q[:, 2:] - np.array(L.offsets(old[key]))).tolist()

    try:
        s["corners"] = moved_places(old["corners"], turn, size).tolist()
        if not S.is_convex(s["corners"]):
            return None
        if s.get("mask"):
            s["mask"] = moved_places(old["mask"], turn, size).tolist()
        if s.get("cut"):
            w, h = size
            rings = [np.clip(moved_places(r, turn, size), 0, (w, h)) for r in old["cut"]["rings"]]
            rings = [r.round(3).tolist() for r in rings if abs(S.signed_area(r.tolist())) > 1.0]      # what has left the picture altogether
            if not rings:
                return None
            s["cut"] = K.clean(dict(old["cut"], rings=rings), size)
        for key in ("warp", "warp_b"):
            if s.get(key):
                pts = grid(s["corners"], key)
                if pts is None:
                    return None
                s[key]["pts"] = pts
        if s.get("auto"):
            f = turned(dict({k: v for k, v in s["auto"]["found"].items() if k in S.PLACES + S.NO_PLACES}, id=1), turn, size) if s["auto"].get("found") else None
            s["auto"] = dict(s["auto"], found=MS.shape_of(f)) if f is not None else None
            if f is None:
                s.pop("auto")                                              # what was measured has left the picture: from now on it counts as made by hand
        return S.clean_surface(s, size, strict=True)
    except ValueError:
        return None


__all__ = ["check", "turned", "moved_places", "dot_field", "camera_shift", "straight"]
