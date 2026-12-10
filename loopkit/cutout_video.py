"""Video cut-outs: a library clip becomes a new Hap Alpha clip that holds only its subject.

    python -m loopkit.cutout_video <clip slug> --library library [--name X] [--at X,Y ...] [--force]

1. The subject is found on frame 0 with the image cut-out (loopkit.cutout.Matting: automatic choice, or the
   points given with --at, as fractions of width and height).
2. That mask is handed to SAM 2.1's video mode (transformers Sam2VideoModel, the same Apache-2.0 checkpoint, see
   MODELS.md), which follows the subject through every frame using its memory of earlier frames.
3. Each frame's soft mask (sigmoid of the logits at full size) becomes alpha; edge colours are decontaminated, the
   colour of transparent pixels is spread outward (stills.dilate_transparent) so block compression leaves no
   fringe, and the frames are encoded as hap_alpha with the clip's own frame rate, frame count, beats, downbeat and
   cue points. The new clip is <slug>-cutout (or --name), tagged cutout, with provenance.cutout.

Loops: propagation runs forward from frame 0, so the last frame's mask can differ from the first's (the subject may
have drifted or changed shape). provenance.cutout.seam_iou records the overlap of the last and first masks (1 is a
seamless mask loop). Memory: all frames are decoded at clip size into RAM (a 96-frame 720p clip is about 265 MB)
and the model keeps its video features on the CPU; clips over MAX_FRAMES frames are refused.
"""
import argparse
import shutil
import sys
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence

import numpy as np

from . import beats as _beats
from . import cutout as _co
from . import encode as _enc
from . import gpu
from . import ingest_media as im
from . import library, seam, sidecar, stills

PROGRAM = "loopkit.cutout_video"
MAX_FRAMES = 600


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Overlap of two masks thresholded at 0.5 (1.0 when both are empty)."""
    ma, mb = np.asarray(a) >= 0.5, np.asarray(b) >= 0.5
    union = (ma | mb).sum()
    return 1.0 if union == 0 else float((ma & mb).sum() / union)


class Sam2Tracker:
    """SAM 2.1 video propagation. track(frames, first_masks) -> per-frame alpha (0..1, frame size)."""
    name = "sam2.1-hiera-small-video"

    def __init__(self, device: Optional[str] = None, half: bool = True):
        import torch
        from transformers import Sam2VideoModel, Sam2VideoProcessor
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        path = gpu.snapshot("sam2")
        self.torch = torch
        self.version = gpu.MODELS["sam2"][1]
        self.model = Sam2VideoModel.from_pretrained(str(path)).eval()
        self.proc = Sam2VideoProcessor.from_pretrained(str(path))
        self.device = gpu.pick_device(device)
        self.half = half
        self.used = None

    def track(self, frames: Sequence[np.ndarray], first_masks: Sequence[np.ndarray]) -> List[np.ndarray]:
        torch = self.torch
        n = len(frames)
        h, w = frames[0].shape[:2]
        obj_ids = list(range(1, len(first_masks) + 1))

        def step(dtype, dev):
            dt = torch.float16 if dtype == "fp16" else torch.float32
            self.model.to(dev, dt)
            sess = self.proc.init_video_session(video=list(frames), inference_device=dev, video_storage_device="cpu",
                                                dtype=dt)
            self.proc.add_inputs_to_inference_session(sess, frame_idx=0, obj_ids=obj_ids,
                                                      input_masks=[np.asarray(m) >= 0.5 for m in first_masks])
            out: List[Optional[np.ndarray]] = [None] * n
            with torch.inference_mode():
                for o in self.model.propagate_in_video_iterator(sess, start_frame_idx=0):
                    lg = self.proc.post_process_masks([o.pred_masks], original_sizes=[[h, w]], binarize=False)[0]
                    lg = lg.float().reshape(-1, h, w).max(0).values
                    out[o.frame_idx] = torch.sigmoid(lg).cpu().numpy()
            del sess
            if any(x is None for x in out):
                raise RuntimeError("the tracker skipped frames")
            return out

        res, self.used = gpu.run_guarded(step, self.device, self.half,
                                         check=lambda r: all(np.isfinite(x).all() for x in r))
        return res

    def close(self) -> None:
        self.model = None
        gpu.free()


class VideoCutout(NamedTuple):
    slug: str
    dir: Path
    sidecar: dict


def cutout_clip(library_root, slug: str, name: Optional[str] = None, points=None, matting=None, tracker=None,
                force: bool = False, ffmpeg: Optional[str] = None) -> VideoCutout:
    """Write <slug>-cutout (or `name`) as a Hap Alpha clip of the subject of clip `slug`. See the module docstring."""
    finfo = _enc.find_ffmpeg([ffmpeg] if ffmpeg else None)
    if not finfo.hap:
        raise RuntimeError("this ffmpeg has no HAP encoder, which cut-out clips need (Hap Alpha)")
    ff = finfo.path
    src = library.clip_paths(library_root, slug)
    data = sidecar.load(src.sidecar)
    if data["alpha"] != "none" and not force:
        raise ValueError(f"{slug} already has transparency (alpha {data['alpha']}); use force to cut it out anyway")
    n = data["frames"]
    if n > MAX_FRAMES:
        raise ValueError(f"{slug} has {n} frames, more than the {MAX_FRAMES} a cut-out holds in memory")
    w, h = data["width"], data["height"]
    frames = im.read_frames(src.dir / data["video"], ff, size=(w, h))
    if len(frames) != n:
        raise ValueError(f"{slug}: decoded {len(frames)} frames, the sidecar says {n}")
    own_m, own_t = matting is None, tracker is None
    m = matting if matting is not None else _co.Matting(points=points)
    gpu.reset_peak()
    tr = None
    try:
        with gpu.Timer() as t_first:
            first = m.cut_out(frames[0])
        settings = m.settings()
        first_alpha = first[..., 3].astype(np.float32) / 255.0
        if own_m:
            m.close()
        tr = tracker if tracker is not None else Sam2Tracker()
        with gpu.Timer() as t_track:
            alphas = tr.track(frames, [first_alpha])
        used = getattr(tr, "used", None)
    finally:
        if own_m:
            m.close()
        if own_t and tr is not None:
            tr.close()
    peak = gpu.peak_mb()
    seam_iou = mask_iou(alphas[-1], alphas[0])
    out_slug = library.unique_slug(library_root, name or f"{slug}-cutout")
    try:
        paths = library.clip_paths(library_root, out_slug, _enc.codec_ext("hap_alpha"))
        thumb = {}

        def written(wr):  # each frame goes to the encoder as the seam check reads it (over black), like ingest
            for i in range(n):
                a = _co.soft_alpha(alphas[i])
                colour = _co.decontaminate(frames[i], a)
                rgba = stills.dilate_transparent(np.dstack([colour, np.clip(np.rint(a * 255), 0, 255).astype(np.uint8)]))
                wr.write(rgba)
                if i == n // 4:
                    thumb["frame"] = stills.composite_on_backdrop(rgba)
                yield stills.composite_on_backdrop(rgba, (0, 0, 0))

        with gpu.Timer() as t_enc:
            with _enc.LoopWriter(ff, paths.video, (w, h), _beats.fps_fraction(data["fps"]), "hap_alpha", n) as wr:
                if n >= 3:
                    seam_m = seam.seam_metrics(written(wr))
                else:
                    seam_m = None
                    for _ in written(wr):
                        pass
        im.write_thumbnail(thumb["frame"], ff, paths.thumbnail, width=320)
        sha, nbytes = sidecar.fingerprint(paths.video)
        opaque = float(np.mean([(np.asarray(x) >= 0.5).mean() for x in alphas]))
        rec = {"applied": True, **settings, "tracker": getattr(tr, "name", "unknown"),
               "tracker_version": getattr(tr, "version", None), "source_clip": slug, "frames": n,
               "seam_iou": round(seam_iou, 4), "opaque_fraction_mean": round(opaque, 4),
               "seconds_first_frame": round(t_first.seconds, 2), "seconds_tracking": round(t_track.seconds, 2),
               "seconds_per_frame": round(t_track.seconds / n, 4), "seconds_encode": round(t_enc.seconds, 2),
               "device": used[1] if used else None, "precision": used[0] if used else None,
               "peak_vram_mb": round(peak, 1)}
        prov = {"program": PROGRAM, "source_hash": data.get("video_sha256"), "source_name": data["video"],
                "closure_detail": f"subject of {slug} cut out with {rec['tracker']}; loop closure as the source "
                                  f"({data['loop_closure']}); mask seam IoU {seam_iou:.3f}", "cutout": rec,
                **sidecar.origin_fields(sidecar.origin_of(data), data["provenance"].get("credit"))}  # as its source
        tags = [t for t in data["tags"] if t != "cutout"] + ["cutout"]
        new = sidecar.new_sidecar(
            video=paths.video_name, width=w, height=h, fps=data["fps"], frames=n, beats=data["beats"],
            codec="hap_alpha", loop_closure=data["loop_closure"], alpha="channel", alpha_premultiplied=False,
            seam=seam_m, downbeat_frame=data["downbeat_frame"], video_sha256=sha, video_bytes=nbytes, tags=tags,
            palette=data["palette"], cue_points=data["cue_points"], thumbnail=paths.thumbnail_name, provenance=prov)
        saved = sidecar.save(paths.sidecar, new)
    except BaseException:
        shutil.rmtree(Path(library_root) / library.CLIPS_DIR / out_slug, ignore_errors=True)
        raise
    print(f"{out_slug}: {n} frames, first frame {t_first.seconds:.1f} s, tracking {t_track.seconds:.1f} s "
          f"({t_track.seconds / n:.2f} s/frame, {rec['device']} {rec['precision']}), encode {t_enc.seconds:.1f} s, "
          f"peak VRAM {peak:.0f} MB, mask seam IoU {seam_iou:.3f}, {100 * opaque:.1f}% opaque on average", flush=True)
    return VideoCutout(out_slug, paths.dir, saved)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m loopkit.cutout_video",
                                 description="Cut the subject out of a library clip into a new Hap Alpha clip.")
    ap.add_argument("clip")
    ap.add_argument("--library", default="library")
    ap.add_argument("--name")
    ap.add_argument("--at", action="append", default=[], metavar="X,Y",
                    help="where the subject is on the first frame, fractions of width and height (repeatable)")
    ap.add_argument("--force", action="store_true", help="also cut out a clip that already has transparency")
    a = ap.parse_args(argv)
    try:
        cutout_clip(a.library, a.clip, name=a.name, points=[_co.parse_point(p) for p in a.at] or None, force=a.force)
    except Exception as e:
        print(f"error: {' '.join(str(e).split()) or type(e).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
