"""What a picture is like, as numbers: how dark, how bright its rims, how its detail is spread over three scales, how much of it changes at once. For tests of looks and for whoever judges them.

Pictures are float, 0..1 as sent to the projector (rows, cols, 3), or 0..255 as whole numbers."""
import numpy as np

SCALES = dict(fine=(2, 6), middle=(8, 24), large=(40, 160))      # px


def light(img):
    """Linear light, 0..1."""
    a = np.asarray(img)
    a = a[..., :3].astype(np.float32) / (255.0 if a.dtype.kind in "ui" else 1.0)
    return (np.clip(a, 0, 1) ** 2.2) @ np.float32([0.2126, 0.7152, 0.0722])


def darkness(img, below=0.04, where=None):
    a = light(img)
    return float((a[where] if where is not None else a).__lt__(below).mean())


def burnt(img, above=0.97):
    """Share of the picture where every colour is at its end: nothing can be told apart there."""
    a = np.asarray(img)
    a = a[..., :3] / (255.0 if a.dtype.kind in "ui" else 1.0)
    return float((a.min(-1) > above).mean())


def scales(img):
    """Share of the picture's variation in each band of sizes, of what lies in the three bands together."""
    import cv2
    a = np.sqrt(light(img))
    blur = lambda s: cv2.GaussianBlur(a, (0, 0), s) if s > 0.3 else a
    out = {}
    for name, (lo, hi) in SCALES.items():
        d = blur(lo / 4) - blur(hi / 2)
        out[name] = float((d * d).mean())
    total = sum(out.values()) or 1.0
    return {k: v / total for k, v in out.items()}


def rim(img, edge, inside, reach=6):
    """How much brighter the brightest light just inside an outline is than the ground just outside it. edge: bool, the outline's pixels; inside: bool, the thing."""
    import cv2
    a = light(img)
    near = cv2.dilate(np.asarray(edge, np.uint8), np.ones((2 * reach + 1,) * 2, np.uint8)) > 0
    i, o = a[near & inside], a[near & ~inside]
    if not len(i) or not len(o):
        return 0.0
    return float((np.percentile(i, 95) + 1e-4) / (np.median(o) + 1e-4))


def moving(a, b, by=0.02):
    """Share of the picture that changes by more than `by` of full light from a to b."""
    return float((np.abs(light(a) - light(b)) > by).mean())
