"""Depth maps for library clips, written as a control map video beside the clip.

    python -m loopkit.depth <clip slug or clip folder> --library library [--force] [--width 480]
    python -m loopkit.depth --all --library library        # every clip that has no depth map yet

For each frame a depth model (Depth Anything V2 Small, Apache-2.0, native in transformers; see MODELS.md) gives a
relative disparity map (large = near). The maps are then made consistent across the clip:

1. Per-frame scale and shift. A single-image model picks its own scale and offset for every frame, which shows as
   whole-picture flicker. Each frame's robust range (2nd and 98th percentile of disparity) is taken as its scale
   and shift, those two numbers are smoothed over time with a zero-phase exponential filter (run forwards and
   backwards, wrapping round the loop so the seam is treated like any other frame), and each frame is mapped
   through its smoothed range.
2. One range for the clip. The 1st and 99th percentile of all mapped frames become 0 and 1 (clipped), so a value
   means the same distance in every frame of the clip. Near is white (1), far is black (0).
3. Motion-aware per-pixel smoothing (videos only). Dense optical flow (OpenCV DIS) between neighbouring frames
   warps the previous smoothed map onto the current frame, which is blended in where the warped value agrees with
   the new one (so new or uncovered areas and fast changes take the new value). Two passes round the loop, so the
   seam has the same history as the rest.

Limits: values are relative, not metres; step 1 assumes each frame spans a similar depth range, so a real change of
range (an object rushing at the camera) is partly normalised away over the filter's time constant (about
1 / (1 - smooth) frames); flow on flat neon or strobing content can be wrong, which the agreement test limits but
does not remove; the per-pixel blend cannot fix a model that is consistently wrong.

Output: <slug>.depth.mov, the same frame count and frame rate as the clip, Hap (DXT1) with the depth as grey
(R = G = B), at `width` pixels wide (default 480, never larger than the clip) and the height that keeps the aspect,
both rounded to a multiple of 4. The sidecar gets control_maps.depth = "<slug>.depth.mov" and
provenance.control_maps.depth = {model, version, settings, timings}. Writing goes through LoopWriter (partial file,
renamed on success) and the sidecar is saved atomically, so an interrupted run leaves the clip as it was.
"""
import argparse
import sys
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import beats as _beats
from . import encode as _enc
from . import gpu
from . import ingest_media as im
from . import library, sidecar

PROGRAM = "loopkit.depth"
MAP_NAME = "depth"
DEFAULT_WIDTH = 480
DEFAULT_BATCH = 4
SMOOTH = 0.8            # EMA coefficient on per-frame scale and shift
FLOW_STRENGTH = 0.6     # weight of the warped history in the per-pixel blend
AGREE = 0.2             # warped history fades out (quadratically) as it differs from the new value by up to this
PCT_FRAME = (2.0, 98.0)
PCT_CLIP = (1.0, 99.0)


def map_name(slug: str) -> str:
    return f"{slug}.{MAP_NAME}.mov"


def map_size(width: int, height: int, target: int = DEFAULT_WIDTH) -> Tuple[int, int]:
    """Size of the depth map: `target` wide (never wider than the clip), aspect kept, both a multiple of 4."""
    w = min(target, width)
    h = height * w / width
    w4 = max(4, int(round(w / 4)) * 4)
    h4 = max(4, int(round(h / 4)) * 4)
    return w4, h4


# ---------------------------------------------------------------- pure numerics

def circular_ema(x: np.ndarray, smooth: float) -> np.ndarray:
    """Zero-phase exponential smoothing of a 1-D sequence that wraps (a loop): forwards then backwards, each pass
    started from its own steady state round the loop, so no frame (including the seam) is special."""
    x = np.asarray(x, np.float64)
    n = len(x)
    if smooth <= 0 or n < 2:
        return x.copy()
    a = float(smooth)

    def one_pass(seq):
        warm = seq[0]
        for v in seq[-min(n, 200):]:  # warm the state on the end of the loop first
            warm = a * warm + (1 - a) * v
        out = np.empty(n)
        s = warm
        for i, v in enumerate(seq):
            s = a * s + (1 - a) * v
            out[i] = s
        return out

    fwd = one_pass(x)
    return one_pass(fwd[::-1])[::-1]


def normalise_clip(raw: np.ndarray, smooth: float = SMOOTH) -> Tuple[np.ndarray, dict]:
    """(N, H, W) disparity (large = near) -> (N, H, W) float32 in 0..1 with near = 1, one range for the clip.
    See the module docstring, steps 1 and 2."""
    d = np.asarray(raw, np.float32)
    if d.ndim != 3 or not np.isfinite(d).all():
        raise ValueError("depth frames must be a finite (N, H, W) array")
    lo = np.array([np.percentile(f, PCT_FRAME[0]) for f in d])
    hi = np.array([np.percentile(f, PCT_FRAME[1]) for f in d])
    los, his = circular_ema(lo, smooth), circular_ema(hi, smooth)
    span = np.maximum(his - los, 1e-6)
    aligned = (d - los[:, None, None].astype(np.float32)) / span[:, None, None].astype(np.float32)
    c0, c1 = np.percentile(aligned, PCT_CLIP[0]), np.percentile(aligned, PCT_CLIP[1])
    out = np.clip((aligned - c0) / max(float(c1 - c0), 1e-6), 0, 1).astype(np.float32)
    return out, {"lo": [round(float(v), 5) for v in (lo.min(), lo.max())],
                 "hi": [round(float(v), 5) for v in (hi.min(), hi.max())],
                 "smooth": smooth, "percentiles": {"frame": list(PCT_FRAME), "clip": list(PCT_CLIP)}}


def _flow(prev_grey: np.ndarray, grey: np.ndarray, dis) -> np.ndarray:
    """Flow from `grey` to `prev_grey` (for each current pixel, where it was), as a remap grid."""
    f = dis.calc(grey, prev_grey, None)
    h, w = grey.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return gx + f[..., 0], gy + f[..., 1]


def flow_blend(depth: np.ndarray, grey: np.ndarray, strength: float = FLOW_STRENGTH, agree: float = AGREE,
               passes: int = 2) -> np.ndarray:
    """Motion-aware temporal smoothing of (N, H, W) 0..1 depth using (N, H, W) uint8 grey frames of the same size.
    The previous smoothed map is warped along the optical flow and blended in where it agrees with the new map.
    Runs `passes` times round the loop and keeps the last, so frame 0 has a history like every other frame."""
    d = np.asarray(depth, np.float32)
    n = len(d)
    if n < 2 or strength <= 0:
        return d.copy()
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grids = [_flow(grey[i - 1], grey[i], dis) for i in range(n)]  # i - 1 wraps for i = 0
    out = d.copy()
    state = d[-1].copy()
    for _ in range(max(1, passes)):
        for i in range(n):
            mx, my = grids[i]
            warped = cv2.remap(state, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w = strength * np.clip(1.0 - ((warped - d[i]) / agree) ** 2, 0, 1)
            state = (w * warped + (1 - w) * d[i]).astype(np.float32)
            out[i] = state
    return out


def to_grey_rgb(d: np.ndarray) -> np.ndarray:
    """0..1 depth -> (H, W, 3) uint8 grey, R = G = B."""
    g = np.clip(np.rint(np.asarray(d, np.float32) * 255), 0, 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


# ---------------------------------------------------------------- the model

class DepthModel:
    """Depth Anything V2 Small through transformers. predict(list of RGB uint8 frames) -> list of disparity maps
    (float32, model resolution, large = near)."""
    name = "depth-anything/Depth-Anything-V2-Small-hf"

    def __init__(self, device: Optional[str] = None, half: bool = True, download: bool = True):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        path = gpu.snapshot("depth", download=download)
        if path is None:
            raise RuntimeError("the depth model is not downloaded (models/hub)")
        self.version = gpu.MODELS["depth"][1]
        self.torch = torch
        self.proc = AutoImageProcessor.from_pretrained(str(path))
        self.model = AutoModelForDepthEstimation.from_pretrained(str(path)).eval()
        self.device = gpu.pick_device(device)
        self.half = half
        self.used = None

    def predict(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]:
        torch = self.torch
        pv = self.proc(images=list(frames), return_tensors="pt")["pixel_values"]
        if self.used is not None and self.used[1] == "cpu":
            plan_dev, plan_half = "cpu", False
        else:
            plan_dev, plan_half = self.device, self.half and (self.used is None or self.used[0] == "fp16")

        def step(dtype, dev):
            dt = torch.float16 if dtype == "fp16" else torch.float32
            self.model.to(dev, dt)
            with torch.inference_mode():
                return self.model(pixel_values=pv.to(dev, dt)).predicted_depth.float().cpu().numpy()

        out, self.used = gpu.run_guarded(step, plan_dev, plan_half, check=lambda r: bool(np.isfinite(r).all()))
        return [o for o in out]

    def close(self) -> None:
        self.model = None
        gpu.free()


# ---------------------------------------------------------------- frames in and out

class DepthResult(NamedTuple):
    slug: str
    status: str          # "written" or "skipped"
    seconds: float
    seconds_per_frame: float
    peak_vram_mb: float
    frames: int


def resolve_target(library_root, target: str) -> str:
    """A clip slug from a slug or a clip folder path."""
    p = Path(target)
    slug = p.name if (p.is_dir() and (p / f"{p.name}.loop.json").is_file()) else target
    try:
        library.check_slug(slug)
    except ValueError:
        raise ValueError(f"not a clip slug or clip folder: {target!r}") from None
    if not library.clip_paths(library_root, slug).sidecar.is_file():
        raise ValueError(f"no clip {slug!r} in {library_root}")
    return slug


def has_depth(library_root, slug: str) -> bool:
    paths = library.clip_paths(library_root, slug)
    try:
        d = sidecar.load(paths.sidecar)
    except ValueError:
        return False
    name = d["control_maps"].get(MAP_NAME)
    return bool(name) and (paths.dir / name).is_file()


def pending(library_root) -> List[str]:
    """Slugs of valid clips without a depth map."""
    return [c.slug for c in library.scan(library_root).clips if not has_depth(library_root, c.slug)]


def make_depth(library_root, slug: str, model=None, width: int = DEFAULT_WIDTH, batch: int = DEFAULT_BATCH,
               smooth: float = SMOOTH, flow: Optional[bool] = None, force: bool = False,
               ffmpeg: Optional[str] = None) -> DepthResult:
    """Compute and register the depth map of one clip. Skips a clip that has one unless force."""
    if has_depth(library_root, slug) and not force:
        print(f"{slug}: has a depth map, skipped (use --force to redo)", flush=True)
        return DepthResult(slug, "skipped", 0.0, 0.0, 0.0, 0)
    finfo = _enc.find_ffmpeg([ffmpeg] if ffmpeg else None)
    if not finfo.hap:
        raise RuntimeError("this ffmpeg has no HAP encoder, which depth maps need")
    ff = finfo.path
    paths = library.clip_paths(library_root, slug)
    data = sidecar.load(paths.sidecar)
    video = paths.dir / data["video"]
    info = im.probe(video, ff)
    n = data["frames"]
    mw, mh = map_size(data["width"], data["height"], width)
    # the model sees frames at up to 2x the map width (it resizes to its own input anyway)
    sw, sh = map_size(data["width"], data["height"], max(width, min(data["width"], 2 * width)))
    own = model is None
    m = model if model is not None else DepthModel()
    gpu.reset_peak()
    raw: List[np.ndarray] = []
    greys: List[np.ndarray] = []
    with gpu.Timer() as t_all:
        try:
            buf: List[np.ndarray] = []
            got = 0
            for f in im.iter_frames(video, ff, size=(sw, sh), info=info):
                got += 1
                buf.append(f)
                greys.append(cv2.cvtColor(cv2.resize(f, (mw, mh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY))
                if len(buf) == batch:
                    raw += [cv2.resize(np.asarray(d, np.float32), (mw, mh), interpolation=cv2.INTER_AREA)
                            for d in m.predict(buf)]
                    buf = []
            if buf:
                raw += [cv2.resize(np.asarray(d, np.float32), (mw, mh), interpolation=cv2.INTER_AREA)
                        for d in m.predict(buf)]
        finally:
            if own:
                used = getattr(m, "used", None)
                m.close()
            else:
                used = getattr(m, "used", None)
        if len(raw) != n:
            raise ValueError(f"{slug}: decoded {len(raw)} frames, the sidecar says {n}")
        norm, stats = normalise_clip(np.stack(raw), smooth=smooth)
        use_flow = (n > 1) if flow is None else (flow and n > 1)
        if use_flow:
            norm = flow_blend(norm, np.stack(greys))
        out = paths.dir / map_name(slug)
        fps = _beats.fps_fraction(data["fps"])
        with _enc.LoopWriter(ff, out, (mw, mh), fps, "hap", n) as wr:
            for d in norm:
                wr.write(to_grey_rgb(d))
    secs = t_all.seconds
    peak = gpu.peak_mb()
    data = sidecar.load(paths.sidecar)  # reload: never write over a change made meanwhile
    data["control_maps"] = {**data["control_maps"], MAP_NAME: map_name(slug)}
    prov = dict(data["provenance"])
    maps = dict(prov.get("control_maps") or {})
    maps[MAP_NAME] = {
        "program": PROGRAM, "model": getattr(m, "name", "unknown"), "version": getattr(m, "version", None),
        "near": "white", "encoding": "hap dxt1 grey (R=G=B), 0 = far, 255 = near, relative within this clip",
        "width": mw, "height": mh, "frames": n, "model_input_width": sw, "smooth": smooth,
        "flow_blend": bool(use_flow), "flow_strength": FLOW_STRENGTH if use_flow else 0.0, "norm": stats,
        "device": used[1] if used else None, "precision": used[0] if used else None,
        "seconds": round(secs, 2), "seconds_per_frame": round(secs / n, 4), "peak_vram_mb": round(peak, 1),
        "created": sidecar.now_iso()}
    prov["control_maps"] = maps
    data["provenance"] = prov
    sidecar.save(paths.sidecar, data)
    print(f"{slug}: depth map {mw}x{mh} x {n} frames in {secs:.1f} s ({secs / n:.3f} s/frame, "
          f"{used[1] if used else '?'} {used[0] if used else ''}, peak VRAM {peak:.0f} MB)", flush=True)
    return DepthResult(slug, "written", secs, secs / n, peak, n)


# ---------------------------------------------------------------- preview

def contact_sheet(library_root, slug: str, out_png, count: int = 6, tile_w: int = 320,
                  ffmpeg: Optional[str] = None) -> Path:
    """A PNG with `count` evenly spaced frames: the picture above, its depth map below."""
    ff = _enc.find_ffmpeg([ffmpeg] if ffmpeg else None).path
    paths = library.clip_paths(library_root, slug)
    data = sidecar.load(paths.sidecar)
    n = data["frames"]
    th = int(round(tile_w * data["height"] / data["width"]))
    pic = im.read_frames(paths.dir / data["video"], ff, size=(tile_w, th))
    dep = im.read_frames(paths.dir / data["control_maps"][MAP_NAME], ff, size=(tile_w, th))
    idx = sorted(set(int(round(i)) for i in np.linspace(0, n - 1, min(count, n))))
    cols = [np.vstack([pic[i], dep[i]]) for i in idx]
    sheet = np.hstack(cols)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    return out_png


# ---------------------------------------------------------------- command line

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m loopkit.depth", description="Write depth map control videos.")
    ap.add_argument("target", nargs="?", help="clip slug or clip folder")
    ap.add_argument("--library", default="library")
    ap.add_argument("--all", action="store_true", help="every clip without a depth map")
    ap.add_argument("--force", action="store_true", help="redo clips that already have one")
    ap.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    ap.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--smooth", type=float, default=SMOOTH)
    ap.add_argument("--no-flow", action="store_true", help="skip the motion-aware per-pixel smoothing")
    ap.add_argument("--sheet", help="also write a contact sheet PNG to this folder")
    a = ap.parse_args(argv)
    try:
        if a.all:
            slugs = [c.slug for c in library.scan(a.library).clips] if a.force else pending(a.library)
        elif a.target:
            slugs = [resolve_target(a.library, a.target)]
        else:
            ap.error("give a clip or --all")
        if not slugs:
            print("nothing to do", flush=True)
            return 0
        model = DepthModel()
        try:
            for s in slugs:
                make_depth(a.library, s, model=model, width=a.width, batch=a.batch, smooth=a.smooth,
                           flow=False if a.no_flow else None, force=a.force)
                if a.sheet:
                    print(f"  sheet: {contact_sheet(a.library, s, Path(a.sheet) / f'{s}.png')}", flush=True)
        finally:
            model.close()
    except Exception as e:
        print(f"error: {' '.join(str(e).split()) or type(e).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
