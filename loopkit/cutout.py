"""Background removal for still images: a picture of an object becomes a cut-out with soft transparency.

    m = Matting()                 # loads the model lazily, once per process
    rgba = m.cut_out(rgb_or_rgba) # (H, W, 4) uint8, straight alpha
    m.close()                     # frees the model and the GPU cache

Model (see MODELS.md for the licence check): SAM 2.1 hiera-small (Apache-2.0), loaded natively by transformers with
no downloaded code. SAM needs a prompt, so the picture is prompted with a grid of points; every point gives three
candidate masks with a predicted quality, and `select_subjects` picks the subject: the candidates that are
confident, stable, do not run along the picture's border, are not tiny or huge, and differ in colour from their
surroundings. Separate objects of similar strength (two eagles) are combined, up to `max_subjects`.

Post-processing (pure numpy / OpenCV, tested without the model):
- the picture is letterboxed (edge pixels replicated, plus a margin) so the model's square input never crops or
  stretches the subject;
- alpha is the sigmoid of the mask logits upsampled to full size: soft, with no threshold;
- `refine_edges` (optional, off by default): an edge-aware guided filter (opencv-contrib ximgproc) in a band around
  the uncertain edge. On the owner's busy neon pictures it left a blurred glow round the subject (see
  test_frames/cutout/eagles-cutout-variants.png), while the plain upsampled logits gave crisp edges;
- `largest_component` (optional) drops small separate specks;
- `feather` (optional) softens the edge;
- `decontaminate`: at semi-transparent pixels the colour is re-estimated as foreground only (solving
  I = a F + (1 - a) B with B and F spread in from nearby clear background and opaque pixels), so no halo of the
  old background shows over a new one.

An injectable `model` (anything with `size`, `name`, `version`, `predict(square_rgb)` and `close()`) keeps the logic
testable. `predict` returns either an alpha map (H, W) in 0..1 or {"logits": (N, s, s), "scores": (N,)}.
"""
import inspect
import math
from typing import NamedTuple, Optional, Tuple

import cv2
import numpy as np

from . import gpu

DEFAULT_MARGIN = 0.04
REAL_TEST_IOU = 0.90          # the real-model test passes above this IoU (measured 0.997 on 2026-12-06)
SELECT_SIDE = 192             # candidates are compared at this size (long side)
GRID = 8                      # prompt points per side
MIN_POINT_SCORE = 0.5         # a given point whose best mask scores lower is left out (the model is unsure)


class Box(NamedTuple):
    """Where the picture sits inside the square model input of side s."""
    x: int
    y: int
    w: int
    h: int
    s: int


# ---------------------------------------------------------------- geometry

def letterbox(rgb: np.ndarray, size: int, margin: float = DEFAULT_MARGIN) -> Tuple[np.ndarray, Box]:
    """The picture scaled to fit inside a size x size square, keeping its aspect, with `margin` (fraction of the
    side) on every side and the edge pixels replicated into the padding (no artificial frame for the model)."""
    h, w = rgb.shape[:2]
    inner = max(1, int(round(size * (1 - 2 * margin))))
    sc = inner / max(h, w)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    interp = cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR
    small = cv2.resize(np.ascontiguousarray(rgb), (nw, nh), interpolation=interp)
    x, y = (size - nw) // 2, (size - nh) // 2
    sq = cv2.copyMakeBorder(small, y, size - nh - y, x, size - nw - x, cv2.BORDER_REPLICATE)
    return sq, Box(x, y, nw, nh, size)


def unletterbox(sq: np.ndarray, box: Box, out_hw: Tuple[int, int]) -> np.ndarray:
    """The part of a square map (of any side, scaled from box.s) under the picture, resized to out_hw."""
    k = sq.shape[0] / box.s
    x0, y0 = box.x * k, box.y * k
    x1, y1 = (box.x + box.w) * k, (box.y + box.h) * k
    h, w = out_hw
    # an affine map from output pixel centres to the square map, so sub-pixel boxes stay exact
    m = np.array([[(x1 - x0) / w, 0, x0 + 0.5 * (x1 - x0) / w - 0.5],
                  [0, (y1 - y0) / h, y0 + 0.5 * (y1 - y0) / h - 0.5]], np.float32)
    return cv2.warpAffine(np.ascontiguousarray(sq, np.float32), m, (w, h),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- alpha cleanup

def soft_alpha(raw: np.ndarray) -> np.ndarray:
    """Clip to 0..1 with no threshold. NaN or infinity is a ValueError (a half-precision failure upstream)."""
    a = np.asarray(raw, np.float32)
    if not np.isfinite(a).all():
        raise ValueError("matting output contains NaN or infinity")
    return np.clip(a, 0.0, 1.0)


def feather(alpha: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian softening of the edge with sigma = radius pixels; 0 returns a copy."""
    a = np.asarray(alpha, np.float32)
    if not radius or radius <= 0:
        return a.copy()
    return np.clip(cv2.GaussianBlur(a, (0, 0), float(radius), borderType=cv2.BORDER_REPLICATE), 0, 1)


def _disk(r: int) -> np.ndarray:
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def largest_component(alpha: np.ndarray, keep_ratio: float = 0.25, grow: Optional[int] = None) -> np.ndarray:
    """Keep the largest opaque region (alpha >= 0.5) and any other region at least keep_ratio of its area; zero the
    rest. The soft edge within `grow` pixels of a kept region is kept unchanged."""
    a = np.asarray(alpha, np.float32)
    binm = (a >= 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
    if n <= 2:
        return a.copy()
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_ids = 1 + np.flatnonzero(areas >= keep_ratio * areas.max())
    keep = np.isin(lab, keep_ids).astype(np.uint8)
    g = grow if grow is not None else max(4, int(round(0.01 * max(a.shape))))
    near = cv2.dilate(keep, _disk(g)) > 0
    return np.where(near, a, 0.0).astype(np.float32)


def refine_edges(rgb: np.ndarray, alpha: np.ndarray, radius: Optional[int] = None, eps: float = 1e-3) -> np.ndarray:
    """Snap a soft mask's edge onto the picture's edges with a guided filter, only near the uncertain edge."""
    a = np.asarray(alpha, np.float32)
    r = radius if radius is not None else max(4, int(round(0.008 * max(a.shape))))
    unsure = ((a > 0.02) & (a < 0.98)).astype(np.uint8)
    if not unsure.any():
        return a.copy()
    band = cv2.dilate(unsure, _disk(2 * r)) > 0
    # a grey guide: OpenCV's 3-channel version degenerates (plain blur) where the channels are equal
    guide = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    g = cv2.ximgproc.guidedFilter(guide, a, int(r), float(eps))
    return np.clip(np.where(band, g, a), 0, 1).astype(np.float32)


def _spread(rgb: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Colour of the weighted pixels spread outward (normalised convolution at growing scales). Returns
    (colour (H, W, 3), confidence (H, W))."""
    img = rgb.astype(np.float32)
    h, wd = w.shape
    out = np.zeros_like(img)
    have = np.zeros(w.shape, bool)
    conf = np.zeros(w.shape, np.float32)
    num0 = img * w[..., None]
    f = 1
    while True:
        # level f: a small blur at 1/f resolution (the same reach as a blur of sigma 1.5 f at full size, far cheaper)
        sw, sh = max(1, wd // f), max(1, h // f)
        if f == 1:
            num, den = num0, w
        else:
            num = cv2.resize(num0, (sw, sh), interpolation=cv2.INTER_AREA)
            den = cv2.resize(w, (sw, sh), interpolation=cv2.INTER_AREA)
        num = cv2.GaussianBlur(num, (0, 0), 1.5)
        den = cv2.GaussianBlur(den, (0, 0), 1.5)
        if f > 1:
            num = cv2.resize(num, (wd, h), interpolation=cv2.INTER_LINEAR)
            den = cv2.resize(den, (wd, h), interpolation=cv2.INTER_LINEAR)
        ok = (den > 0.02) & ~have
        out[ok] = num[ok] / den[ok][:, None]
        conf[ok] = 1.0 / f
        have |= ok
        if have.all() or (sw <= 2 and sh <= 2):
            break
        f *= 2
    return out, conf


def decontaminate(rgb: np.ndarray, alpha: np.ndarray, lo: float = 0.02, hi: float = 0.98) -> np.ndarray:
    """Foreground colour at semi-transparent pixels, so the old background does not show as a halo.

    F_near is the colour of nearby opaque pixels, B_near that of nearby clear background. Where B_near is known,
    I = a F + (1 - a) B gives F = (I - (1 - a) B_near) / a, trusted in proportion to a; the rest comes from F_near.
    Opaque pixels (alpha >= hi) never change; clear pixels get F_near (they are invisible, but it helps the
    later block compression)."""
    img = np.asarray(rgb[..., :3], np.float32)
    a = np.asarray(alpha, np.float32)
    f_near, _ = _spread(img, (a >= hi).astype(np.float32))
    b_near, _ = _spread(img, (a <= lo).astype(np.float32))
    am = np.maximum(a, 1e-3)[..., None]
    f_solve = np.clip((img - (1 - a[..., None]) * b_near) / am, 0, 255)
    wsol = np.clip(a, 0, 1)[..., None]
    f = wsol * f_solve + (1 - wsol) * f_near
    out = np.where((a >= hi)[..., None], img, f)
    out = np.where((a <= lo)[..., None], f_near, out)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def parse_point(text: str) -> Tuple[float, float]:
    """"x,y" as fractions of the picture's width and height (0..1, from the top left) -> (x, y)."""
    try:
        x, y = (float(v) for v in str(text).split(","))
    except ValueError:
        raise ValueError(f"a point is x,y as fractions from 0 to 1, got {text!r}") from None
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError(f"a point is x,y as fractions from 0 to 1, got {text!r}")
    return x, y


def has_real_alpha(arr: np.ndarray, min_fraction: float = 0.001) -> bool:
    """True when an RGBA picture has real transparency: at least min_fraction of pixels below alpha 251."""
    a = np.asarray(arr)
    if a.ndim != 3 or a.shape[2] != 4:
        return False
    return float((a[..., 3] <= 250).mean()) >= min_fraction


# ---------------------------------------------------------------- choosing the subject

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def candidate_scores(probs: np.ndarray, scores: np.ndarray, rgb: np.ndarray) -> list:
    """One dict per candidate mask (all at the size of rgb): its saliency score and the parts it is made of."""
    n, h, w = probs.shape
    img = rgb.astype(np.float32)
    border = np.zeros((h, w), bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    ring_k = _disk(max(2, int(round(0.04 * max(h, w)))))
    diag = math.hypot(h, w) / 2
    yy, xx = np.mgrid[0:h, 0:w]
    out = []
    for i in range(n):
        p = probs[i]
        m = p > 0.5
        area = float(m.mean())
        d = {"index": i, "pred": float(scores[i]), "area": area, "score": 0.0}
        if area <= 0:
            out.append(d)
            continue
        stab = float((p > 0.75).sum() / max(1, (p > 0.25).sum()))
        bfrac = float(m[border].mean())
        ring = (cv2.dilate(m.astype(np.uint8), ring_k) > 0) & ~m
        contrast = float(np.linalg.norm(img[m].mean(0) - img[ring].mean(0))) if ring.any() else 0.0
        cy, cx = yy[m].mean(), xx[m].mean()
        cent = 1.0 - 0.3 * min(1.0, math.hypot(cy - h / 2, cx - w / 2) / diag)
        if area < 0.003 or area > 0.75:
            area_t = 0.0
        elif area < 0.01:
            area_t = (area - 0.003) / 0.007
        elif area > 0.5:
            area_t = (0.75 - area) / 0.25
        else:
            area_t = 1.0
        s = max(0.0, d["pred"]) * stab * (1 - bfrac) ** 2 * (0.3 + 0.7 * min(1.0, contrast / 80.0)) * cent * area_t
        d.update(stability=stab, border=bfrac, contrast=contrast, score=float(s))
        out.append(d)
    return out


def select_subjects(probs: np.ndarray, scores: np.ndarray, rgb: np.ndarray, max_subjects: int = 3,
                    min_ratio: float = 0.5) -> Tuple[np.ndarray, list]:
    """Pick the subject among candidate masks (probabilities, all at rgb's size). The best candidate is taken,
    then others scoring at least min_ratio of it that barely overlap what is already taken (separate objects).
    Returns (alpha = max of the chosen, list of the chosen candidates' dicts). If no candidate qualifies, the one
    with the best predicted quality is used (and marked fallback)."""
    probs = np.asarray(probs, np.float32)
    info = candidate_scores(probs, np.asarray(scores, np.float32), rgb)
    order = sorted((d for d in info if d["score"] > 0), key=lambda d: -d["score"])
    chosen: list = []
    taken = np.zeros(probs.shape[1:], bool)
    for d in order:
        if len(chosen) >= max_subjects:
            break
        m = probs[d["index"]] > 0.5
        if chosen:
            if d["score"] < min_ratio * chosen[0]["score"]:
                break
            if (m & taken).sum() > 0.2 * max(1, m.sum()):
                continue
        chosen.append(d)
        taken |= m
    if not chosen:
        best = max(info, key=lambda d: d["pred"])
        chosen = [dict(best, fallback=True)]
    alpha = np.max(probs[[d["index"] for d in chosen]], axis=0)
    return alpha, chosen


# ---------------------------------------------------------------- the model

class Sam2Subject:
    """SAM 2.1 hiera-small, prompted with a grid of points. predict() returns candidate mask logits and scores."""
    name = "sam2.1-hiera-small"
    size = 1024
    wants_box = True

    def __init__(self, device: Optional[str] = None, half: bool = True, grid: int = GRID, download: bool = True):
        import torch
        from transformers import Sam2Model, Sam2Processor
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()  # the sam2_video -> sam2 checkpoint note is expected
        path = gpu.snapshot("sam2", download=download)
        if path is None:
            raise RuntimeError("the cut-out model is not downloaded (models/hub)")
        self.version = gpu.MODELS["sam2"][1]
        self.torch = torch
        self.model = Sam2Model.from_pretrained(str(path)).eval()
        self.proc = Sam2Processor.from_pretrained(str(path))
        self.device = gpu.pick_device(device)
        self.half, self.grid = half, grid
        self.used = None

    def _points(self, box: Optional[Box]) -> np.ndarray:
        if box is None:
            box = Box(0, 0, self.size, self.size, self.size)
        g = self.grid
        xs = box.x + (np.arange(g) + 0.5) / g * box.w
        ys = box.y + (np.arange(g) + 0.5) / g * box.h
        return np.array([(x, y) for y in ys for x in xs], np.float32)

    def predict(self, sq: np.ndarray, box: Optional[Box] = None, points=None) -> dict:
        """Candidates for a grid of prompt points, or for the given points (square pixel coordinates), in which
        case "groups" says which point each candidate belongs to."""
        torch = self.torch
        pv = self.proc(images=sq, return_tensors="pt")["pixel_values"]
        pts = np.asarray(points, np.float32).reshape(-1, 2) if points else self._points(box)

        def step(dtype, dev):
            dt = torch.float16 if dtype == "fp16" else torch.float32
            self.model.to(dev, dt)
            logits, ious = [], []
            with torch.inference_mode():
                emb = self.model.get_image_embeddings(pv.to(dev, dt))
                for i in range(0, len(pts), 16):
                    p = torch.from_numpy(pts[i:i + 16]).to(dev, dt)[None, :, None, :]
                    lab = torch.ones(p.shape[:3], dtype=torch.long, device=dev)
                    o = self.model(input_points=p, input_labels=lab, image_embeddings=emb, multimask_output=True)
                    logits.append(o.pred_masks[0].float().flatten(0, 1).cpu().numpy())
                    ious.append(o.iou_scores[0].float().flatten().cpu().numpy())
            return np.concatenate(logits), np.concatenate(ious)

        (lg, sc), self.used = gpu.run_guarded(step, self.device, self.half,
                                              check=lambda r: bool(np.isfinite(r[0]).all() and np.isfinite(r[1]).all()))
        out = {"logits": lg, "scores": sc}
        if points:
            out["groups"] = np.repeat(np.arange(len(pts)), len(sc) // len(pts))
        return out

    def close(self) -> None:
        self.model = None
        gpu.free()


def model_available() -> bool:
    return gpu.available("sam2")


class Matting:
    """Cut-outs with one model loaded once. Settings are recorded in provenance through settings()."""

    def __init__(self, model=None, margin: float = DEFAULT_MARGIN, feather_px: float = 0.0, decontaminate: bool = True,
                 largest_only: bool = False, refine: bool = False, max_subjects: int = 3, device: Optional[str] = None,
                 points=None):
        self._model = model
        self.points = [tuple(float(v) for v in p) for p in points] if points else None
        self.margin, self.feather_px, self.decon = margin, feather_px, decontaminate
        self.largest_only, self.refine, self.max_subjects, self.device = largest_only, refine, max_subjects, device
        self.last_stats: dict = {}

    @property
    def model(self):
        if self._model is None:
            with gpu.Timer() as t:
                self._model = Sam2Subject(device=self.device)
            print(f"cut-out model loaded in {t.seconds:.1f} s on {self._model.device}", flush=True)
        return self._model

    def settings(self) -> dict:
        m = self.model
        return {"model": m.name, "version": getattr(m, "version", None), "margin": self.margin,
                "feather_px": self.feather_px, "decontaminate": self.decon, "largest_only": self.largest_only,
                "refine_edges": self.refine, "max_subjects": self.max_subjects,
                "points": [list(p) for p in self.points] if self.points else None}

    def cut_out(self, arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr)
        if a.ndim != 3 or a.shape[2] not in (3, 4) or a.dtype != np.uint8:
            raise ValueError("expected an (H, W, 3 or 4) uint8 picture")
        rgb = np.ascontiguousarray(a[..., :3])
        h, w = rgb.shape[:2]
        m = self.model
        gpu.reset_peak()
        with gpu.Timer() as t:
            sq, box = letterbox(rgb, m.size, self.margin)
            params = inspect.signature(m.predict).parameters
            kw = {}
            if getattr(m, "wants_box", False) and "box" in params:
                kw["box"] = box
            if self.points:
                if "points" not in params:
                    raise ValueError(f"the model {m.name} does not take prompt points")
                kw["points"] = [(box.x + x * box.w, box.y + y * box.h) for x, y in self.points]
            res = m.predict(sq, **kw)
            chosen = None
            dropped: list = []
            if isinstance(res, dict):
                lg, sc = np.asarray(res["logits"], np.float32), np.asarray(res["scores"], np.float32)
                k = SELECT_SIDE / max(h, w)
                sh, sw = max(8, int(round(h * k))), max(8, int(round(w * k)))
                small_rgb = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
                if "groups" in res:  # explicit points: the best-scored mask of each point, no automatic choice
                    gr = np.asarray(res["groups"])
                    chosen = []
                    for g in np.unique(gr):
                        idx = np.flatnonzero(gr == g)
                        i = int(idx[np.argmax(sc[idx])])
                        pt = list(self.points[int(g)])
                        if sc[i] < MIN_POINT_SCORE:  # the model is unsure what is at this point: leave it out
                            dropped.append(pt)
                            print(f"note: no confident mask at point {pt[0]:g},{pt[1]:g} (best score "
                                  f"{sc[i]:.2f} < {MIN_POINT_SCORE}), point left out", flush=True)
                            continue
                        chosen.append({"index": i, "pred": float(sc[i]), "point": pt})
                    if not chosen:
                        raise ValueError("no confident mask at any of the given points: try points nearer the "
                                         "middle of the subject")
                else:
                    probs = np.stack([_sigmoid(unletterbox(x, box, (sh, sw))) for x in lg])
                    _, chosen = select_subjects(probs, sc, small_rgb, self.max_subjects)
                alpha = np.max(np.stack([_sigmoid(unletterbox(lg[d["index"]], box, (h, w))) for d in chosen]), 0)
            else:
                alpha = unletterbox(np.asarray(res, np.float32), box, (h, w))
            alpha = soft_alpha(alpha)
            if self.refine:
                alpha = refine_edges(rgb, alpha)
            if self.largest_only:
                alpha = largest_component(alpha)
            if self.feather_px:
                alpha = feather(alpha, self.feather_px)
            colour = decontaminate(rgb, alpha) if self.decon else rgb
            if a.shape[2] == 4:
                alpha = alpha * (a[..., 3].astype(np.float32) / 255.0)
            out = np.dstack([colour, np.clip(np.rint(alpha * 255), 0, 255).astype(np.uint8)])
        used = getattr(m, "used", None)
        self.last_stats = {
            "seconds": round(t.seconds, 3), "device": used[1] if used else getattr(m, "device", "cpu"),
            "precision": used[0] if used else None, "peak_vram_mb": round(gpu.peak_mb(), 1),
            "opaque_fraction": float((out[..., 3] >= 128).mean()), "dropped_points": dropped,
            "subjects": None if chosen is None else [
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()} for d in chosen]}
        return out

    def close(self) -> None:
        if self._model is not None:
            self._model.close()
            self._model = None
        gpu.free()
