"""Offline bake runner: renders a BakeRecipe through Stage's existing Compositor and loopkit's LoopWriter.

Does not invent a second renderer: the default render path instantiates `stage.render.Compositor` on a standalone
OpenGL context (no window opened, preview disabled, output flash limiter off unless the caller opts in), warms up any required clips and
3D models, steps the recipe's plans frame by frame into an offscreen RGBA8 target, and pipes the top-down frames into
`loopkit.encode.LoopWriter` (preferring Hap for cheap decode on Lean targets, falling back to H.264 intra).

Tests inject a pure-Python `frame_renderer` (or a fake `Compositor` + `fbo`) and a fake `popen` factory, so no GPU
and no real ffmpeg binary are required during automated testing.
"""
import hashlib
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterator, Optional, Tuple

import numpy as np

from loopkit import encode as _lk_enc
from loopkit import library as _lk_lib
from loopkit import seam as _lk_seam

from . import library_entry as _entry
from . import recipe as _rec


@dataclass(frozen=True)
class BakeResult:
    slug: str
    status: str                  # "written" | "skipped"
    codec: str
    size: Tuple[int, int]
    frames: int
    video_bytes: int
    seam: Optional[dict]
    seconds: float
    credits_path: Optional[Path] = None

    def as_dict(self) -> dict:
        return {
            "slug": self.slug,
            "status": self.status,
            "codec": self.codec,
            "size": list(self.size),
            "frames": self.frames,
            "video_bytes": self.video_bytes,
            "seam": self.seam,
            "seconds": round(self.seconds, 3),
            "credits_file": self.credits_path.name if self.credits_path else None,
        }


def _seam_frame(frame: np.ndarray) -> np.ndarray:
    """Viewable RGB frame for loopkit's seam metric (straight alpha composited over black)."""
    if frame.shape[2] == 4 and frame[..., 3].min() < 255:
        return frame[..., :3].astype(np.float32) * (frame[..., 3:4].astype(np.float32) / 255.0)
    return frame[..., :3]


def render_via_compositor(
    rec: _rec.BakeRecipe,
    compositor,
    fbo,
    *,
    alpha: bool = False,
    clip_meta: Optional[dict] = None,
) -> Iterator[np.ndarray]:
    """Render every frame of `rec` through a Stage `Compositor` into `fbo`, yielding top-down uint8 frames.

    OpenGL framebuffers have row 0 at the bottom; frames are flipped vertically so ffmpeg receives top-down video,
    matching `stage/recorder.py` and `stage/render/sheet.py`.
    """
    plans = _rec.build_plans(rec, clip_meta=clip_meta)
    w, h = fbo.size
    dt = 1.0 / float(rec.fps)
    for plan in plans:
        compositor.render(plan, target=fbo, dt=dt)
        raw = fbo.read(components=4)
        rgba = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)[::-1]
        if alpha:
            yield np.ascontiguousarray(rgba)
        else:
            yield np.ascontiguousarray(rgba[..., :3])


class StageCompositorRenderer:
    """Offline standalone OpenGL renderer backed by Stage's own `stage.render.Compositor`.

    Opens no window, no microphone, no webcam. The output flash limiter is opt-in, as in a live show: it is off
    unless `flash_limit=True` is passed (the bake CLI's `--flash-limit`). A bake never forces it on.
    """

    def __init__(self, library_root, *, warmup_timeout_s: float = 15.0, flash_limit: bool = False):
        self.flash_limit = bool(flash_limit)
        self.library_root = Path(library_root)
        self.models_dir = self.library_root / "models"
        self.warmup_timeout_s = float(warmup_timeout_s)

    def compositor_kwargs(self) -> dict:
        """Keyword arguments for the offline Compositor (no preview; the limiter follows the opt-in setting)."""
        return dict(models_dir=self.models_dir, preview_rate=None, flash_limit=self.flash_limit)

    def _library_clip_index(self) -> Tuple[Dict[str, str], Dict[str, dict]]:
        paths: Dict[str, str] = {}
        meta: Dict[str, dict] = {}
        scan = _lk_lib.scan(self.library_root)
        for c in scan.clips:
            cid = c.data["id"]
            vpath = str(self.library_root / c.rel_video)
            paths[cid] = vpath
            paths[c.slug] = vpath
            info = {"frames": int(c.data["frames"]), "beats": float(c.data["beats"])}
            meta[cid] = info
            meta[c.slug] = info
        return paths, meta

    def __call__(self, rec: _rec.BakeRecipe, size: Tuple[int, int], fps: int, frames: int) -> Iterator[np.ndarray]:
        import moderngl
        from stage.decode.cache import ClipCache
        from stage.decode.loader import LoopLoader
        from stage.render.compositor import Compositor

        clip_paths, clip_meta = self._library_clip_index()
        ctx = moderngl.create_standalone_context(require=330)
        loader = LoopLoader(max_workers=2)
        cache = ClipCache(ctx, loader)
        tex = ctx.texture(size, 4)
        fbo = ctx.framebuffer([tex])
        comp = Compositor(
            ctx,
            cache,
            size,
            resolve_path=lambda cid: clip_paths.get(cid),
            **self.compositor_kwargs(),
        )
        try:
            # Warm up required clips/skins so frame 0 renders with loaded textures
            req_clips = rec.required_clips()
            for cid in req_clips:
                p = clip_paths.get(cid)
                if p:
                    cache.want(cid, p)
            deadline = time.monotonic() + self.warmup_timeout_s
            while req_clips and time.monotonic() < deadline:
                cache.service()
                if all((h := cache.get(cid)) is not None and getattr(h, "frames_ready", 0) > 0 for cid in req_clips):
                    break
                time.sleep(0.01)

            # Warm up required 3D models by issuing one probe render if needed
            if rec.required_models():
                first_plan = _rec.build_plan_at(rec, 0, frames, clip_meta=clip_meta)
                while time.monotonic() < deadline:
                    comp.render(first_plan, target=fbo, dt=0.0)
                    st = comp.stats().get("models") or {}
                    if st.get("loading", 0) == 0:
                        break
                    time.sleep(0.01)

            want_alpha = bool(rec.alpha and rec.codec != "h264_intra")
            yield from render_via_compositor(rec, comp, fbo, alpha=want_alpha, clip_meta=clip_meta)
        finally:
            comp.release()
            fbo.release()
            tex.release()
            cache.release()
            loader.close()
            ctx.release()


class Unfinished(Exception):
    """The time was up. What is drawn is kept; the same call goes on from there."""


def _drawn_by():
    """A short name for the code that draws: pieces drawn before a change to it are not joined with pieces drawn after."""
    here, h = Path(__file__).resolve().parent, hashlib.sha256()
    for p in [here / "scene.py", here / "beatgrid.py", here / "casting.py", *sorted((here.parent / "mapping").glob("*.py"))]:
        h.update(p.read_bytes())
    return h.hexdigest()[:8]


def _without_alpha(f):
    """The picture's three colours, whole in memory: numpy hands on a view with gaps, and whoever measures, keeps or packs it pays for them each time (0.03 s a picture of 1920 x 1080)."""
    try:
        import cv2
        return cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGBA2RGB)
    except ImportError:
        return np.ascontiguousarray(f[..., :3])


def render_scene(library_root, models_dir=None, keep=None, seconds=None):
    """The renderer for recipes of kind "scene": the live looks themselves, full screen, without any mapping (stage.bake.scene).
    keep: a folder for the finished pictures, so that a long scene can be drawn in pieces of `seconds`; it is emptied when the clip is done."""
    def run(rec, size, fps, frames):
        if keep is None:
            yield from draw(rec, size, fps, frames)
            return
        at = Path(keep) / f"{rec.recipe_key()[:20]}-{_drawn_by()}"
        at.mkdir(parents=True, exist_ok=True)
        path = lambda i: at / f"{i:05d}.npy"      # noqa: E731                not packed: packing took longer than drawing
        have = next((i for i in range(frames) if not path(i).is_file()), frames)
        end = time.monotonic() + (1e9 if seconds is None else seconds)
        if have < frames:
            for i, f in enumerate(draw(rec, size, fps, frames, have), have):
                np.save(at / "part.npy", f if f.shape[2] == 4 and rec.alpha else np.ascontiguousarray(f[..., :3]))      # (in one go: a view would be written bit by bit)
                (at / "part.npy").replace(path(i))
                if time.monotonic() >= end and i + 1 < frames:
                    raise Unfinished(f"{i + 1} of {frames} pictures")
            if seconds is not None and end - time.monotonic() < 0.7 * seconds:      # packing them into the film takes a while too: that begins with the next call
                raise Unfinished(f"all {frames} pictures, not packed yet")
        for i in range(frames):
            yield np.load(path(i))
        shutil.rmtree(at, ignore_errors=True)

    def draw(rec, size, fps, frames, start=0):
        s = _rec.scene_of(rec.params, rec.beats, rec.bpm)
        if s.count(fps) != frames:
            raise ValueError("the recipe and the scene count different frames")
        for f in s.frames(size, fps, models_dir or Path(library_root) / "models", start=start):
            yield f if rec.alpha else _without_alpha(f)
    return run


def _resolve_ffmpeg(ffmpeg: Optional[str], has_hap: Optional[bool]) -> Tuple[str, bool]:
    if ffmpeg is not None and has_hap is not None:
        return ffmpeg, bool(has_hap)
    info = _lk_enc.find_ffmpeg([ffmpeg] if ffmpeg else None)
    if not info.path:
        raise RuntimeError("ffmpeg was not found on PATH or via imageio-ffmpeg; cannot encode baked clips")
    return info.path, (bool(has_hap) if has_hap is not None else bool(info.hap))


def bake_one(
    rec: _rec.BakeRecipe,
    library_root,
    *,
    frame_renderer: Optional[Callable] = None,
    ffmpeg: Optional[str] = None,
    has_hap: Optional[bool] = None,
    popen: Callable = subprocess.Popen,
    thumb_source: Optional[Path] = None,
    on_frame: Optional[Callable[[int, int], None]] = None,
    flash_limit: bool = False,
) -> BakeResult:
    """Bake a single `BakeRecipe` into `library_root` and write its sidecar, thumbnail, and credits sidecar.

    Cleans up its reserved clip folder on any failure so partial outputs are never left behind.
    `flash_limit` is the opt-in output flash limiter for the default GL renderer (off unless asked; never forced).
    """
    t0 = time.monotonic()
    lib_root = Path(library_root)
    ff_exe, ff_hap = _resolve_ffmpeg(ffmpeg, has_hap)
    codec = _rec.choose_codec(rec.codec, has_hap=ff_hap, alpha=rec.alpha)
    size = _rec.align_size(rec.size, codec)
    frames = rec.frames()
    want_alpha = codec == "hap_alpha"

    renderer = frame_renderer if frame_renderer is not None else render_scene(lib_root) if rec.kind == "scene" else StageCompositorRenderer(lib_root, flash_limit=flash_limit)
    slug = _lk_lib.unique_slug(lib_root, rec.slug_base())
    paths = _lk_lib.clip_paths(lib_root, slug, _lk_enc.codec_ext(codec))
    try:
        thumb_holder: Dict[str, np.ndarray] = {}
        thumb_idx = frames // 4

        def _stream(writer):
            for i, raw_frame in enumerate(renderer(rec, size, rec.fps, frames)):
                arr = np.asarray(raw_frame, dtype=np.uint8)
                if want_alpha:
                    if arr.shape[2] == 3:
                        alpha_ch = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
                        arr = np.concatenate([arr, alpha_ch], axis=2)
                    frame = np.ascontiguousarray(arr)
                else:
                    frame = np.ascontiguousarray(arr[..., :3])
                writer.write(frame)
                if i == thumb_idx or "f" not in thumb_holder:
                    thumb_holder["f"] = frame.copy()
                if on_frame is not None:
                    on_frame(i + 1, frames)
                yield _seam_frame(frame)

        with _lk_enc.LoopWriter(ff_exe, paths.video, size, rec.fps, codec, frames, popen=popen) as writer:
            if frames >= 3:
                seam_info = _lk_seam.seam_metrics(_stream(writer))
            else:
                for _ in _stream(writer):
                    pass
                seam_info = {"metric": _lk_seam.METRIC, "score": None, "accel": None, "stall": False}

        sc_data, cr_path = _entry.write_baked_sidecars(
            paths,
            rec,
            size=size,
            codec=codec,
            frames=frames,
            seam_info=seam_info,
            thumb_frame=thumb_holder.get("f"),
            thumb_source=thumb_source,
        )
        nbytes = int(sc_data.get("video_bytes") or (paths.video.stat().st_size if paths.video.is_file() else 0))
    except BaseException:
        shutil.rmtree(paths.dir, ignore_errors=True)
        raise

    return BakeResult(
        slug=slug,
        status="written",
        codec=codec,
        size=size,
        frames=frames,
        video_bytes=nbytes,
        seam=seam_info,
        seconds=time.monotonic() - t0,
        credits_path=cr_path,
    )
