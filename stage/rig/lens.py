"""The webcam's own bend. A wide lens draws straight lines curved, so "straight in the photo" would be curved on the wall.

One number describes it well enough for webcams: a point at distance r from the middle (1 = half the photo's width) is drawn at
r (1 + bend r^2). It can be found from the scan itself, because the projector's side has next to no bend: between a flat wall
and an undistorted photo there is one perspective; and whatever the wall's shape, every projector pixel must lie on one line in
an undistorted photo's view (the epipolar line). The right bend is the one that makes these hold best. `estimate` says how sure
it is, and gives no correction when it is not."""
from typing import NamedTuple

import numpy as np

RANGE = (-0.22, 0.10)          # barrel to slight pincushion
OFF = 2.0                      # projector px: further off than this counts no more (another surface, an outlier)


class Lens(NamedTuple):
    bend: float
    size: tuple                # the photo's width and height

    def _norm(self, p):
        return (np.asarray(p, float) - np.array(self.size) / 2.0) / (self.size[0] / 2.0)

    def _back(self, u):
        return u * (self.size[0] / 2.0) + np.array(self.size) / 2.0

    def undo(self, p):
        """Photo places -> where a lens without bend would have drawn them (same scale in the middle)."""
        d = self._norm(p)
        if not self.bend:
            return self._back(d)
        u = d
        for _ in range(15):
            u = d / (1 + self.bend * (u ** 2).sum(-1, keepdims=True))
        return self._back(u)

    def redo(self, p):
        """The other way: places in the straightened view -> places in the photo."""
        u = self._norm(p)
        return self._back(u * (1 + self.bend * (u ** 2).sum(-1, keepdims=True)))

    def at_corner(self):
        """How far the bend moves the photo's corner, in pixels."""
        c = np.array([[0.0, 0.0]])
        return float(np.linalg.norm(self.undo(c) - c))


def straight(size):
    return Lens(0.0, tuple(size))


def _samples(scan, n, seed):
    ys, xs = np.nonzero(scan["ok"])
    k = np.random.default_rng(seed).choice(len(xs), min(n, len(xs)), replace=False)
    return np.stack([xs[k] + 0.5, ys[k] + 0.5], 1), np.stack([scan["px"][ys[k], xs[k]], scan["py"][ys[k], xs[k]]], 1).astype(float)


def _flat_cost(c, p, bend, size):
    """(cost, share of places on the main flat surface): how well one perspective explains the biggest flat part."""
    import cv2
    u = Lens(bend, size).undo(c)
    H, m = cv2.findHomography(u, p, cv2.RANSAC, 1.5, maxIters=200)
    if H is None:
        return OFF ** 2, 0.0
    m = m.ravel() > 0
    H2, _ = cv2.findHomography(u[m], p[m], 0)
    H = H if H2 is None else H2
    r = np.linalg.norm(cv2.perspectiveTransform(u[:, None], H)[:, 0] - p, axis=1)
    return float(np.mean(np.minimum(r, OFF) ** 2)), float((r < 0.6).mean())


def _line_cost(c, p, bend, size):
    """How far projector places lie from the line their photo place allows, whatever the wall's shape."""
    import cv2
    u = Lens(bend, size).undo(c)
    su, sp = size[0] / 2.0, 640.0
    a, b = (u - np.array(size) / 2.0) / su, (p - p.mean(0)) / sp
    F, m = cv2.findFundamentalMat(a, b, cv2.FM_LMEDS)
    if F is None or F.shape != (3, 3):
        return OFF ** 2
    if m is not None and m.sum() > 50:
        F2, _ = cv2.findFundamentalMat(a[m.ravel() > 0], b[m.ravel() > 0], cv2.FM_8POINT)
        F = F2 if F2 is not None and F2.shape == (3, 3) else F
    ha = np.hstack([a, np.ones((len(a), 1))]) @ F.T
    d = np.abs((ha[:, :2] * b).sum(1) + ha[:, 2]) / np.maximum(np.linalg.norm(ha[:, :2], axis=1), 1e-12) * sp
    return float(np.mean(np.minimum(d, OFF) ** 2))


def _smallest(cost):
    """(bend, cost) of the smallest cost over RANGE: a coarse look, then closing in."""
    x = np.linspace(*RANGE, 17)
    y = [cost(v) for v in x]
    k = int(np.argmin(y))
    lo, hi = x[max(k - 1, 0)], x[min(k + 1, len(x) - 1)]
    for _ in range(4):
        x = np.linspace(lo, hi, 7)
        y = [cost(v) for v in x]
        k = int(np.argmin(y))
        lo, hi = x[max(k - 1, 0)], x[min(k + 1, len(x) - 1)]
    return float(x[k]), float(y[k])


def estimate(scan, n=1500):
    """dict(lens, sure, how, spread, words). `lens` is the straight one when the bend could not be found."""
    size = (scan["px"].shape[1], scan["px"].shape[0])
    tries = {"flat": [], "lines": []}
    share, costs = [], {"flat": [], "lines": []}
    for seed in range(3):
        c, p = _samples(scan, n, seed)
        if len(c) < 500:
            break
        b, y = _smallest(lambda v: _flat_cost(c, p, v, size)[0])
        tries["flat"].append(b)
        costs["flat"].append(y)
        share.append(_flat_cost(c, p, b, size)[1])
        b, y = _smallest(lambda v: _line_cost(c, p, v, size))
        tries["lines"].append(b)
        costs["lines"].append(y)
    if not share:
        return _unknown(size, "too little of the wall was measured")
    out = {k: (float(np.median(v)), float(np.ptp(v)), float(np.median(costs[k]))) for k, v in tries.items()}
    how = "flat" if np.median(share) > 0.6 else "lines"
    bend, spread, _ = out[how]
    pixels = lambda v: Lens(v, size).at_corner()  # noqa: E731
    doubt = abs(pixels(bend + spread) - pixels(bend)) + abs(pixels(bend - spread) - pixels(bend))
    if doubt > 8.0 or min(abs(bend - RANGE[0]), abs(bend - RANGE[1])) < 1e-3:
        return dict(_unknown(size, "the wall gave no clear answer"), tried=out, share=float(np.median(share)))
    lens = Lens(bend, size)
    return dict(lens=lens, sure=True, how=how, spread=round(doubt, 1), tried=out, share=float(np.median(share)),
                words=f"The webcam's lens bends its picture by up to {lens.at_corner():.0f} pixels. This is corrected.")


def _unknown(size, why):
    return dict(lens=straight(size), sure=False, how="", spread=None, tried={}, share=0.0,
                words=f"The webcam's lens bend could not be measured ({why}). Straight lines will look straight in the webcam's own picture, but "
                      "may curve a little on the wall, most near the edges.")
