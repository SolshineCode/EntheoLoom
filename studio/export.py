"""Batch export of Loop Studio looks into the loop library.

    python -m studio.export LOOK --library library --beats 8 --bpm 120 --seeds 1,2,3 --palettes neon,gold
                            --size 1280x720 --fps 30 [--alpha] [--codec hap|hap_q] [--supersample N] [--set name=value]

One clip per (seed, palette). Each variation: the look's variation axes take values from the seed (Look.variation),
`--set` overrides win; frames are rendered by studio.render (feedback looks warm up first), piped to loopkit's
LoopWriter (Hap, Hap Q, or Hap Alpha with --alpha for looks with a transparent background), and the sidecar gets
loop_closure "exact", the measured seam, a thumbnail, tags, the palette's colours and provenance (look, parameters,
seed, palette, studio version, a key over all of these, feedback warm-up record).

Restart-safe: a variation whose key is already in the library (a clip folder named after the variation, or that
name plus -2, -3 ...) is skipped. A clip is never written into an existing folder: loopkit.library.unique_slug
reserves a fresh one, so a clip made by anything else is never touched. If a variation fails, its reserved folder is
removed and the error is raised, so the library is left as it was.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence

import numpy as np
from PIL import Image

from loopkit import encode as _enc
from loopkit import library, seam, sidecar
from loopkit.encode import LoopWriter

from . import PROGRAM, VERSION
from . import looks as lk
from . import palettes as _pal
from . import phase as _ph
from .render import GLSL_DIR, Renderer

POPEN = subprocess.Popen          # the encoder process factory (tests replace it)
THUMB_W = 320


class Result(NamedTuple):
    slug: str
    status: str                   # "written" or "skipped"
    seam: Optional[dict]
    seconds: float


# ---------------------------------------------------------------- parsing

def parse_size(text) -> tuple:
    m = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", str(text))
    if not m or int(m.group(1)) < 4 or int(m.group(2)) < 4:
        raise ValueError(f"size must look like 1280x720, got {text!r}")
    return int(m.group(1)), int(m.group(2))


def parse_ints(text) -> List[int]:
    try:
        out = [int(t) for t in str(text).replace(" ", "").split(",") if t]
    except ValueError:
        raise ValueError(f"expected whole numbers like 1,2,3, got {text!r}") from None
    if not out:
        raise ValueError("expected at least one number")
    return out


def parse_names(text) -> List[str]:
    out = [t.strip() for t in str(text).split(",") if t.strip()]
    if not out:
        raise ValueError("expected at least one name")
    return out


def parse_fps(text):
    f = Fraction(str(text)).limit_denominator(1001)
    if f <= 0:
        raise ValueError(f"bad fps {text!r}")
    return int(f) if f.denominator == 1 else f


# ---------------------------------------------------------------- identity

def slug_for(look, palette: str, seed: int, beats, alpha: bool = False) -> str:
    return library.slugify(f"{look.name}-{palette}-s{seed}{'-a' if alpha else ''}-{beats}b")


def _source_hash(look) -> str:
    lib = (GLSL_DIR / "lib.glsl").read_text(encoding="utf-8")
    return hashlib.sha256((lib + "\n" + look.source).encode("utf-8")).hexdigest()


def variation_key(look, values, seed, palette, beats, bpm, fps, size, codec, supersample) -> str:
    """sha256 over everything that decides the pixels: look name and shader source, values, seed, palette, timing,
    size, codec, supersampling and the studio version."""
    blob = json.dumps({"look": look.name, "source": _source_hash(look), "values": {k: float(v) for k, v in
                       sorted(values.items())}, "seed": int(seed), "palette": palette, "beats": beats, "bpm": float(bpm),
                       "fps": str(Fraction(fps).limit_denominator(1001)), "size": list(size), "codec": codec,
                       "supersample": supersample, "studio": VERSION}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def find_existing(library_root, base_slug: str, key: str) -> Optional[str]:
    """Slug of a clip in the library whose provenance carries this variation key (base slug or base-N), or None."""
    clips = Path(library_root) / library.CLIPS_DIR
    if not clips.is_dir():
        return None
    pat = re.compile(re.escape(base_slug) + r"(-\d+)?")
    for d in sorted(clips.iterdir()):
        if not (d.is_dir() and pat.fullmatch(d.name)):
            continue
        sc = d / f"{d.name}.loop.json"
        try:
            data = sidecar.load(sc)
        except (ValueError, OSError):
            continue
        extra = data.get("provenance", {}).get("extra") or {}
        if data["provenance"].get("program") == PROGRAM and extra.get("key") == key and (d / data["video"]).is_file():
            return d.name
    return None


def check_request(look, alpha: bool, size, codec: Optional[str]) -> str:
    """The codec to use, or ValueError for a request that cannot be honoured (checked before anything is written)."""
    w, h = size
    if w % 4 or h % 4:
        raise ValueError(f"HAP needs width and height divisible by 4, got {w}x{h}")
    if alpha:
        if not look.transparent:
            raise ValueError(f"look {look.name} has a background (transparent: false), so it has no alpha to export")
        if codec not in (None, "hap_alpha"):
            raise ValueError("--alpha exports Hap Alpha; leave --codec out")
        return "hap_alpha"
    if codec not in (None, "hap", "hap_q"):
        raise ValueError(f"codec must be hap or hap_q, got {codec!r}")
    return codec or look.codec


# ---------------------------------------------------------------- export

_ff_cache: dict = {}


def _ffmpeg(path: Optional[str]):
    """loopkit.encode.find_ffmpeg, remembered per path for the life of the process (a probe can take seconds on a
    loaded machine, and a batch calls this once per export)."""
    if path not in _ff_cache:
        info = _enc.find_ffmpeg([path] if path else None)
        if info.path and info.hap:
            _ff_cache[path] = info
        return info
    return _ff_cache[path]


def _thumbnail(frame: np.ndarray, path: Path) -> None:
    rgb = frame[..., :3].astype(np.float32)
    if frame.shape[2] == 4:                                       # straight alpha: show it over black
        rgb = rgb * (frame[..., 3:4].astype(np.float32) / 255.0)
    img = Image.fromarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8))
    w, h = img.size
    img.resize((THUMB_W, max(1, round(h * THUMB_W / w))), Image.LANCZOS).save(path, quality=90)


def _seam_frame(frame: np.ndarray) -> np.ndarray:
    """What a viewer sees of a frame (straight alpha composited over black), for the seam check."""
    if frame.shape[2] == 4 and frame[..., 3].min() < 255:
        return frame[..., :3].astype(np.float32) * (frame[..., 3:4].astype(np.float32) / 255.0)
    return frame[..., :3]


def export_variation(renderer: Renderer, look, library_root, seed: int, palette: str, beats, bpm, fps, alpha: bool,
                     codec: str, ffmpeg: str, overrides: Optional[dict] = None) -> Result:
    t0 = time.time()
    frames = _ph.frames_for(beats, bpm, fps)
    values = look.variation(seed, overrides)
    key = variation_key(look, values, seed, palette, beats, bpm, fps, renderer.size, codec, renderer.ss)
    base = slug_for(look, palette, seed, beats, alpha)
    hit = find_existing(library_root, base, key)
    if hit:
        return Result(hit, "skipped", None, time.time() - t0)
    renderer.set_look(look, values=values, palette=palette, seed=seed, beats=beats, frames=frames)
    slug = library.unique_slug(library_root, base)
    paths = library.clip_paths(library_root, slug, _enc.codec_ext(codec))
    try:
        thumb = {}

        def tee():
            for i, f in enumerate(renderer.frames(frames, alpha=alpha)):
                frame = f if alpha else np.ascontiguousarray(f[..., :3])
                wr.write(frame)
                if i == frames // 4:
                    thumb["f"] = f.copy()
                yield _seam_frame(f)

        with LoopWriter(ffmpeg, paths.video, renderer.size, fps, codec, frames, popen=POPEN) as wr:
            m = seam.seam_metrics(tee()) if frames >= 3 else {"metric": seam.METRIC, "score": None, "accel": None,
                                                              "stall": False}
        _thumbnail(thumb.get("f", np.zeros((renderer.size[1], renderer.size[0], 4), np.uint8)), paths.thumbnail)
        sha, nbytes = sidecar.fingerprint(paths.video)
        warm = renderer.warmup
        warm_rec = None
        if look.feedback and warm is not None:
            warm_rec = {"passes": warm.passes, "converged": warm.converged, "residual": warm.residual,
                        "threshold": warm.threshold, "history": [round(h, 4) for h in warm.history]}
            detail = (f"exact: feedback warm-up {warm.passes} passes of the whole loop, frame 0 residual "
                      f"{warm.residual:.3f} (threshold {warm.threshold}), then the last pass recorded")
        else:
            detail = "exact: rendered from loop phase only, every motion a whole number of cycles per loop"
        score = "none" if m["score"] is None else f"{m['score']:.3f}"
        detail += f"; seam {score}"
        extra = {"look": look.name, "title": look.title, "family": look.family, "params": values,
                 "palette": palette, "seed": seed, "studio_version": VERSION, "key": key,
                 "supersample": renderer.ss, "alpha": alpha, "warmup": warm_rec,
                 "uniforms": look.uniforms(values, beats)}
        prov = {"program": PROGRAM, "preset": look.name, "seed": seed, "code_version": VERSION,
                "source_hash": _source_hash(look), "source_name": f"{look.name}.glsl", "closure_detail": detail[:500],
                "extra": extra}
        tags = list(look.tags) + ["loopstudio", palette.replace("_", "-")] + (["alpha"] if alpha else [])
        data = sidecar.new_sidecar(
            video=paths.video_name, width=renderer.size[0], height=renderer.size[1], fps=fps, frames=frames,
            beats=beats, codec=codec, loop_closure="exact", alpha="channel" if alpha else "none",
            alpha_premultiplied=False, seam=m, video_sha256=sha, video_bytes=nbytes, tags=tags,
            palette=_pal.hex_colours(palette), thumbnail=paths.thumbnail_name, provenance=prov)
        sidecar.save(paths.sidecar, data)
    except BaseException:
        shutil.rmtree(paths.dir, ignore_errors=True)
        raise
    return Result(slug, "written", m, time.time() - t0)


def export(look_name: str, library_root, beats=8, bpm=120, seeds: Sequence[int] = (1,),
           palettes: Optional[Sequence[str]] = None, size=(1280, 720), fps=30, alpha=False, codec: Optional[str] = None,
           supersample: Optional[int] = None, overrides: Optional[dict] = None, ctx=None, ffmpeg: Optional[str] = None,
           log=print) -> List[Result]:
    """Export every (seed, palette) variation of a look. See the module docstring."""
    look = lk.load(look_name)
    pals = list(palettes or [look.palette])
    for p in pals:
        if p not in _pal.PALETTES:
            raise ValueError(f"unknown palette {p!r} (have: {', '.join(_pal.names())})")
    if not (isinstance(beats, int) and beats > 0):
        raise ValueError(f"beats must be a positive whole number, got {beats!r}")
    size = tuple(size)
    codec = check_request(look, alpha, size, codec)
    _ph.frames_for(beats, bpm, fps)                                  # refuses a loop that is not whole frames
    if overrides:
        look.values(overrides)                                       # unknown names raise before any work
    finfo = _ffmpeg(ffmpeg)
    if not finfo.path or not finfo.hap:
        raise RuntimeError("no ffmpeg with a HAP encoder found")
    own = ctx is None
    if own:
        import moderngl
        ctx = moderngl.create_standalone_context(require=330)
    r = Renderer(ctx, size, supersample=supersample or look.supersample)
    out = []
    try:
        for s in seeds:
            for p in pals:
                res = export_variation(r, look, library_root, s, p, beats, bpm, fps, alpha, codec, finfo.path,
                                       overrides)
                sc = res.seam["score"] if res.seam else None
                log(f"{res.slug} {res.status}" + (f" seam {sc:.3f}" if sc is not None else "")
                    + f" ({res.seconds:.1f} s)")
                out.append(res)
    finally:
        r.release()
        if own:
            ctx.release()
    return out



def _parse_set(items) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"--set takes name=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = float(v)
    return out


def main(argv=None, ctx=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m studio.export", description="Export Loop Studio looks into the loop library.")
    ap.add_argument("look")
    ap.add_argument("--library", default="library")
    ap.add_argument("--beats", type=int, default=8)
    ap.add_argument("--bpm", type=float, default=120.0)
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--palettes", default=None, help="comma-separated palette names (default: the look's own)")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--fps", default="30")
    ap.add_argument("--alpha", action="store_true")
    ap.add_argument("--codec", choices=("hap", "hap_q"), default=None)
    ap.add_argument("--supersample", type=int, choices=(1, 2, 3), default=None)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    a = ap.parse_args(argv)
    try:
        res = export(a.look, a.library, beats=a.beats, bpm=a.bpm, seeds=parse_ints(a.seeds),
                     palettes=parse_names(a.palettes) if a.palettes else None, size=parse_size(a.size),
                     fps=parse_fps(a.fps), alpha=a.alpha, codec=a.codec, supersample=a.supersample,
                     overrides=_parse_set(a.set), ctx=ctx)
    except Exception as e:  # one line and exit 1, whatever went wrong
        print(f"error: {' '.join(str(e).split()) or type(e).__name__}", file=sys.stderr)
        return 1
    print(f"{sum(r.status == 'written' for r in res)} written, {sum(r.status == 'skipped' for r in res)} skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
