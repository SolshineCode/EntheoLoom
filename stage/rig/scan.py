"""A structured-light scan: for every camera pixel, the projector pixel that lights it, how sure that is, and why not.

Coarse stripes (Gray code, each followed by its inverse) say which 16 px cell; a smooth wave of 32 px in four quarter turns
says where inside it, to a fraction of a pixel. Comparing a picture with its inverse makes the answer independent of steady
room light and of the wall's colour. The result is saved in the format stage.mapping.objscan and tools/room_scan.py use:

    decode.npz    px, py (float32), ok (bool), size          photo.jpg     what the camera saw, projector white
    quality.npz   sigma (projector px, one standard deviation, estimated from the noise), white, black     confidence.png
"""
import json

import numpy as np

from . import light as L
from .aim import direct
from .room import Stop
from .steady import compare, wander

MIN_CONTRAST = 14.0            # grey levels between white and black for a camera pixel to count as lit
SURE = 4.0                     # a stripe and its inverse must differ by this many times the noise
LEVELS = np.array([0, 40, 80, 120, 160, 200, 255]) / 255.0


def response(photos, black, white, lit):
    """(levels, light 0..1) the camera sees for each projector level, both rising: projector and camera curve together."""
    span = (white - black)[lit]
    y = [0.0] + [float(np.median((p - black)[lit] / span)) for p in photos] + [1.0]
    y = np.maximum.accumulate(np.clip(y, 0, 1)) + np.arange(len(y)) * 1e-6
    return LEVELS, y / y[-1]


def decode(black, white, codes, turns, size, noise, cell=L.COARSE, period=L.PERIOD, least=MIN_CONTRAST):
    """codes: {(axis, bit): picture minus inverse}; turns: {(axis, k): picture}; noise: of one averaged photo.
    Returns px, py, ok, sigma."""
    ok = (white - black) >= max(least, 3.0 * SURE * noise)
    out, var = [], np.zeros(black.shape, np.float32)
    for axis, n in (("x", size[0]), ("y", size[1])):
        value, prev = np.zeros(black.shape, np.int32), np.zeros(black.shape, np.int32)
        for b in range(L.bits(n, cell) - 1, -1, -1):
            prev ^= (codes[(axis, b)] > 0).astype(np.int32)     # Gray to binary, most significant first
            value |= prev << b
        coarse = (value + 0.5) * cell
        c, s = turns[(axis, 0)] - turns[(axis, 2)], turns[(axis, 1)] - turns[(axis, 3)]
        swing = np.hypot(c, s)                                  # twice the wave's height
        fine = np.arctan2(s, c) / (2 * np.pi) * period
        # The stripes only choose which period; the wave says where in it. At the edge of a stripe the code may name the
        # neighbouring cell, half a period away: still the right period, unless blur or noise broke a second bit too.
        x = fine + period * np.rint((coarse - fine) / period)
        ok &= (np.abs(x - coarse) <= 0.75 * cell) & (x > -1.0) & (x < n + 1.0) & (swing >= 1.5 * SURE * noise)
        var += (period / (2 * np.pi) * np.sqrt(2.0) * noise / np.maximum(swing, 1e-3)) ** 2
        out.append(x.astype(np.float32))
    return out[0], out[1], ok, np.sqrt(var)


def without_outliers(px, py, ok, reach=2, slack=1.5):
    """Drop pixels that disagree with their neighbours: farther from the local middle than `slack` px plus twice what the
    neighbourhood itself varies, or with too few trusted neighbours."""
    import cv2
    k = 2 * reach + 1
    keep = ok.copy()
    near = cv2.blur(ok.astype(np.float32), (k, k))
    for v in (px, py):
        # holes pull one way in each of the two medians; where they agree the middle is certain
        lo = cv2.medianBlur(np.where(ok, v, np.float32(-1e4)).astype(np.float32), k)
        hi = cv2.medianBlur(np.where(ok, v, np.float32(1e4)).astype(np.float32), k)
        dev = np.where(ok, np.maximum(np.maximum(lo - v, v - hi), 0.0), 0.0).astype(np.float32)
        spread = cv2.blur(dev, (k, k)) / np.maximum(near, 1e-3)
        keep &= dev <= slack + 2.0 * np.minimum(spread, 4.0)
    # and the outermost ring: half of such a pixel's light comes from the other side of the edge
    return cv2.erode((keep & (near > 0.5)).astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=1).astype(bool) & ok


def glow(white, black, reach=4, share=0.45):
    """Pixels much dimmer than one close by: at the picture's edge or a shadow's, blur lights them with a neighbour's light,
    and they would name the neighbour's place."""
    import cv2
    light = (np.clip(white, 0, 255) / 255) ** 2.2 - (np.clip(black, 0, 255) / 255) ** 2.2
    return light < share * cv2.dilate(light.astype(np.float32), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8))


WEAK_LINE, WEAK_SIGMA, WEAK_CROWD = 1.5, 2.0, 3      # px beside the line, px of noise, neighbours that must agree


def _advance(px, py):
    """How much of the projector's picture one photo pixel covers: hardly any where stray light repeats its neighbour's place."""
    import cv2
    x, y = (cv2.blur(v.astype(np.float32), (3, 3)) for v in (px, py))
    d = lambda v, axis: (np.roll(v, -1, axis) - np.roll(v, 1, axis)) / 2
    return np.abs(d(x, 1) * d(y, 0) - d(x, 0) * d(y, 1))


def regained(px, py, ok, sigma, span, dim):
    """Pixels on patterned, dark or broken-up things (printed cloth, carved wood, leaves) that the rules for smooth walls threw away, judged
    another way: camera and projector are two eyes, so whatever a pixel sees, its answer must lie on that pixel's line on the projector.
    The lines are learnt from the trusted pixels. On real scans from different places the other camera confirmed 95 to 97 of 100."""
    import cv2

    from .views import _sampson, cells
    h, w = ok.shape
    view = dict(px=px, py=py, ok=ok, size=(float(np.ceil(px[ok].max() + 1)), float(np.ceil(py[ok].max() + 1)))) if ok.any() else None
    if view is None:
        return np.zeros_like(ok)
    there, at = cells(view, 8)
    j, i = np.nonzero(there)
    if len(j) < 200:
        return np.zeros_like(ok)
    F, _ = cv2.findFundamentalMat(at[there], np.stack([(i + 0.5) * 8, (j + 0.5) * 8], 1), cv2.USAC_MAGSAC, 1.0, 0.9999, 20000)
    if F is None or F.shape != (3, 3):
        return np.zeros_like(ok)
    # `dim`: much darker than a neighbour. Either a dark patch of a pattern, or only that neighbour's light, blurred over an edge
    step = _advance(px, py)
    usual = float(np.median(step[ok]))
    solid = cv2.erode(ok.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    near = cv2.blur(solid.astype(np.float32), (31, 31)) > 0                      # and never far from anything sure
    # beside a large dark area it is always an edge: the rim of the picture, or of a shadow
    n, lab, stats, _ = cv2.connectedComponentsWithStats((span < MIN_CONTRAST).astype(np.uint8), connectivity=4)
    large = np.isin(lab, [c for c in range(1, n) if stats[c, cv2.CC_STAT_AREA] > 1500]).astype(np.uint8)
    rim = cv2.dilate(large, np.ones((9, 9), np.uint8)) > 0
    brink = cv2.dilate(large, np.ones((5, 5), np.uint8)) > 0                       # right at it even a bright pixel is half its neighbour
    maybe = (span >= MIN_CONTRAST) & (sigma < WEAK_SIGMA) & ~ok & near & ~brink & (~dim | (~rim) & ((step > 0.45 * usual) & (step < 5.0 * usual)))
    ys, xs = np.nonzero(maybe)
    maybe[ys, xs] = _sampson(F, np.stack([xs + 0.5, ys + 0.5], 1), np.stack([px[ys, xs], py[ys, xs]], 1).astype(float)) < WEAK_LINE
    either, crowd = maybe | ok, np.zeros(ok.shape, int)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                x, y, m = (np.roll(v, (dy, dx), (0, 1)) for v in (px, py, either))
                crowd += m & (np.hypot(x - px, y - py) < 4.0)
    return maybe & (crowd >= WEAK_CROWD)


def scan(cam, average=None, cell=L.COARSE, period=L.PERIOD, linear=True, tries=3):
    """A whole scan with a Shooter: a dict with px, py, ok, sigma, white, black, photo, size, seconds, discarded, why."""
    for _ in range(tries):
        try:
            r = _scan(cam, average, cell, period, linear)
        except Stop as ex:
            if ex.kind != "relit":
                raise
            cam.log(f"{ex}: scanning again")
            continue
        if r is not None:
            return r
    raise Stop("moving", "the camera, the projector, the light or something in the picture changed during every scan")


def _scan(cam, average, cell, period, linear):
    """One try; None when the room was another one at the end than at the start."""
    clock, size = cam.clock, cam.light.size
    t0, thrown = clock.now(), cam.discarded
    cam.ring = None
    taken = []

    def shot(picture, **kw):
        taken.append(clock.now())
        return cam.photo(picture, average, **kw)
    photo = shot(L.flat(size, 255), colour=True)
    white = photo if photo.ndim == 2 else photo @ np.array([0.299, 0.587, 0.114], np.float32)
    black = shot(L.flat(size, 0))
    lit = (white - black) >= MIN_CONTRAST
    if lit.mean() < 0.01:
        raise Stop("unusable", "the camera sees almost nothing of the projector's light: is it pointing at the picture, and is the room dark?")
    cam.set_ring(white, black, lit)
    curve = None
    if linear:
        curve = response([cam.photo(L.flat(size, round(v * 255)), average) for v in LEVELS[1:-1]], black, white, lit)
    names, pairs = [], []
    del taken[2:]                                                     # the levels in between only make the curve
    for axis, b, img, inv in L.gray_code(size, cell):
        names.append((axis, b))
        pairs += [shot(img), shot(inv)]
    keys, singles = [], []
    for axis, k, img in L.waves(size, period, curve):
        keys.append((axis, k))
        singles.append(shot(img))
    again = shot(L.flat(size, 255))
    cam.light.black()
    # a picture and its inverse add up to white, in light and not in the photo's own scale
    add = lambda a, b: (np.clip(a, 0, 255) ** 2.2 + np.clip(b, 0, 255) ** 2.2) ** (1 / 2.2)
    n = len(pairs)
    whites = [(taken[0], white)] + [((taken[2 + i] + taken[3 + i]) / 2, add(pairs[i], pairs[i + 1])) for i in range(0, n, 2)]
    all_, crept = wander([white, black, photo, *pairs, *singles], [taken[0], taken[1], taken[0], *taken[2:2 + n + len(singles)]], whites, again)
    white, black, photo, pairs, singles = all_[0], all_[1], all_[2], all_[3:3 + n], all_[3 + n:]
    if any(crept):
        cam.log(f"the camera's picture crept by {np.hypot(*crept):.2f} photo pixels during the scan: taken out")
    codes = {k: pairs[2 * i] - pairs[2 * i + 1] for i, k in enumerate(names)}
    turns = dict(zip(keys, singles))
    noise = cam.noise / np.sqrt(average or cam.average)
    by_itself = direct(np.hypot(turns[("x", 0)] - turns[("x", 2)], turns[("x", 1)] - turns[("x", 3)]), white - black, MIN_CONTRAST)
    steady = compare(white, again, by_itself if by_itself.mean() > 0.01 else lit)
    if not steady["ok"]:
        cam.log(f"the room is not as it was at the start: {steady['words']}: scanning again")
        return None
    if steady["words"]:
        cam.log(steady["words"])
    px, py, raw, sigma = decode(black, white, codes, turns, size, noise, cell, period)
    ok = without_outliers(px, py, raw & ~glow(white, black))
    weak = regained(px, py, ok, sigma, white - black, glow(white, black))
    if ok.any():                                                      # never better than the neighbours say
        sigma = sigma * max(1.0, np.nan_to_num(scatter(px, py, ok)) / max(float(np.median(sigma[ok])), 1e-6))
    sigma, ok = np.where(weak, np.maximum(2 * sigma, 0.8), sigma), ok | weak
    return dict(px=px, py=py, ok=ok, weak=weak, sigma=sigma.astype(np.float32), white=white, black=black, photo=photo, size=tuple(size),
                seconds=clock.now() - t0, discarded=cam.discarded - thrown, noise=float(noise), outliers=int((raw & ~ok).sum()), direct=by_itself, steady=dict(steady, crept=[round(v, 3) for v in crept]),
                lit=float(lit.mean()), trusted=float((ok & by_itself).sum() / max(by_itself.sum(), 1)), why=words(ok, by_itself, white, black, sigma))


def scatter(px, py, ok, apart=3):
    """The noise of one photo pixel's answer in projector px, from how much neighbours along a stripe disagree. The frames of a webcam repeat
    each other's faults (its own noise filter, its compression), so the noise seen between frames is too small, on a real one by four times;
    this agreed with the difference between real scans to a tenth. nan when too little was measured."""
    out = []
    for v, axis in ((px, 0), (py, 1)):
        m = np.roll(ok, apart, axis) & ok & np.roll(ok, -apart, axis)
        if m.sum() < 500:
            return float("nan")
        d = (np.roll(v, apart, axis) - 2 * v + np.roll(v, -apart, axis))[m]
        out.append(1.4826 * float(np.median(np.abs(d - np.median(d)))) / 6 ** 0.5)
    return float(np.mean(out))


def words(ok, lit, white, black, sigma):
    """What is wrong with a scan, in plain words, worst first; empty when nothing is."""
    out = []
    share = (ok & lit).sum() / max(lit.sum(), 1)
    if share < 0.8:
        out.append(f"only {share:.0%} of what the projector lights could be measured")
    if np.median(black[lit]) > 90:
        out.append("the room is too bright: switch lights off or close the curtains")
    if np.median((white - black)[lit]) < 40:
        out.append("the projector's light is weak in the photo: darker room, longer exposure, or a lighter surface")
    if (white[lit] >= 250).mean() > 0.02:
        out.append("parts of the photo are burnt out: shorter exposure")
    if ok.any() and np.median(sigma[ok]) > 0.5:
        out.append("the stripes are faint or blurred: check the focus of projector and camera")
    return out


def summary(r):
    s = r["sigma"][r["ok"]]
    return dict(size=list(r["size"]), camera=[r["px"].shape[1], r["px"].shape[0]], seconds=round(r["seconds"], 1), lit=round(r["lit"], 4),
                trusted=round(r["trusted"], 4), outliers=r["outliers"], discarded=r["discarded"], noise=round(r["noise"], 3),
                sigma_px=round(float(np.median(s)), 4) if len(s) else None, why=r["why"], **({"steady": r["steady"]} if "steady" in r else {}),
                **({"regained": round(float(r["weak"].mean()), 4)} if "weak" in r else {}))


def save(r, folder):
    import cv2
    p = np.clip(np.rint(r["photo"]), 0, 255).astype(np.uint8)
    cv2.imwrite(str(folder / "photo.jpg"), p if p.ndim == 2 else p[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    np.savez_compressed(folder / "decode.npz", px=r["px"], py=r["py"], ok=r["ok"], size=np.array(r["size"], np.int32))
    np.savez_compressed(folder / "quality.npz", **{k: r[k].astype(np.float16) for k in ("sigma", "white", "black")},
                        **{k: r[k] for k in ("direct", "weak", "moved") if k in r})
    cv2.imwrite(str(folder / "confidence.png"), confidence(r)[..., ::-1])
    (folder / "scan.json").write_text(json.dumps(summary(r), indent=1), encoding="utf-8")


def load(folder):
    with np.load(folder / "decode.npz", allow_pickle=False) as d:
        r = dict(px=d["px"], py=d["py"], ok=d["ok"], size=tuple(int(v) for v in d["size"]))
    with np.load(folder / "quality.npz", allow_pickle=False) as d:
        r.update({k: d[k].astype(np.float32) for k in ("sigma", "white", "black")})
        r.update({k: d[k] for k in ("direct", "weak", "moved") if k in d.files})      # older scans do not have them
    return r


def with_photo(r, folder):
    """The loaded scan with its colour photo (RGB), when there is one of the same size."""
    import cv2
    p = cv2.imread(str(folder / "photo.jpg"))
    return dict(r, photo=p[..., ::-1]) if p is not None and p.shape[:2] == r["ok"].shape else r


def completed(r):
    """A loaded scan with what `regained` adds, also for one made before that existed."""
    if "weak" in r:
        return r
    weak = regained(r["px"], r["py"], r["ok"], r["sigma"], r["white"] - r["black"], glow(r["white"], r["black"]))
    return dict(r, weak=weak, ok=r["ok"] | weak, sigma=np.where(weak, np.maximum(2 * r["sigma"], 0.8), r["sigma"]))


def confidence(r):
    """RGB: green sure, yellow less so, red lit but not usable, over a dim photo."""
    out = np.repeat((np.clip(r["white"], 0, 255) * 0.35)[..., None], 3, axis=2)
    bad = np.clip(r["sigma"] / 0.5, 0, 1)
    lit, ok = (r["white"] - r["black"]) >= MIN_CONTRAST, r["ok"]
    out[ok] = 0.45 * out[ok] + 0.55 * np.stack([255 * bad, 255 - 60 * bad, 40 * (1 - bad)], axis=2)[ok]
    out[lit & ~ok] = 0.45 * out[lit & ~ok] + 0.55 * np.array([235, 30, 30])
    return np.clip(out, 0, 255).astype(np.uint8)
