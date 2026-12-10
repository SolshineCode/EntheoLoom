"""Still images for the loop library: detect, decode through ffmpeg, size onto a HAP-legal canvas, fix the colour of
transparent pixels.

An image becomes a one-frame Hap Alpha clip (see ingest.ingest_image). This module holds the parts that need no
library: whether a file is a still image, decoding it to straight RGBA, the sizing rules, and the dilation that
keeps block compression from smearing the colour of transparent pixels into the edges.

Decoding is ffmpeg only (no Pillow): one frame, `-pix_fmt rgba`, ffmpeg's own autorotate for EXIF orientation, and
the picture comes back as a PAM stream whose header states the size, so a rotated or rescaled picture needs no
guessing. A file path is only ever an argument to ffmpeg/ffprobe.
"""
import os
import re
import subprocess
from pathlib import Path
from typing import NamedTuple, Optional, Tuple

import numpy as np

from . import ingest_media as im

IMAGE_EXTS = (".png", ".webp", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif")   # an animated GIF / WebP is routed as a video (still_info)
DEFAULT_MAX_SIDE = 2048
MAX_SIDE = 8192                 # the player accepts at most 8192 on a side
MIN_SIDE = 4
MAX_SOURCE_PIXELS = 200_000_000  # refuse an absurd picture before ffmpeg is asked to decode it
DILATE_PIXELS = 8               # how far the colour of opaque pixels is spread into transparent areas
BACKDROP = (0x20, 0x20, 0x20)   # thumbnail background
_NOWIN = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def has_image_extension(name) -> bool:
    """True when the file name ends in one of IMAGE_EXTS, in any letter case."""
    return Path(str(name)).suffix.lower() in IMAGE_EXTS


def still_info(path, ffmpeg: str) -> Optional[im.VideoInfo]:
    """The probe result when `path` is a still image (image extension and exactly one frame), else None.

    None also for an animated file (an animated WebP) so the caller can treat it as a video. A file with an image
    extension that ffmpeg cannot read at all (empty, or not a picture) is a ValueError that says so.
    """
    if not has_image_extension(path):
        return None
    try:
        info = im.probe(path, ffmpeg)
    except ValueError as e:
        raise ValueError(f"cannot read {Path(str(path)).name} as an image or video: {e}") from None
    return info if info.frames == 1 else None


def is_still_image(path, ffmpeg: str) -> bool:
    return still_info(path, ffmpeg) is not None


class Canvas(NamedTuple):
    """Where a picture sits on the canvas that is encoded. All sizes in pixels."""
    src_w: int
    src_h: int
    scaled_w: int
    scaled_h: int
    width: int
    height: int
    pad_left: int
    pad_right: int
    pad_top: int
    pad_bottom: int


def check_max_side(max_side) -> int:
    if isinstance(max_side, bool) or not isinstance(max_side, int) or not MIN_SIDE <= max_side <= MAX_SIDE:
        raise ValueError(f"max_side must be a whole number from {MIN_SIDE} to {MAX_SIDE}, got {max_side!r}")
    return max_side


def scaled_size(w: int, h: int, max_side: int) -> Tuple[int, int]:
    """(w, h) scaled down, never up, so the longer side is at most max_side; aspect kept, rounded half up."""
    s = min(1.0, max_side / max(w, h))
    return max(1, int(w * s + 0.5)), max(1, int(h * s + 0.5))


def fit_canvas(w: int, h: int, max_side: int) -> Canvas:
    """Scale down to max_side, then pad (never crop or stretch) to the next multiple of 4 on each side, centred.
    The odd pixel of an uneven padding goes to the right and the bottom."""
    check_max_side(max_side)
    if not (isinstance(w, int) and isinstance(h, int) and w >= 1 and h >= 1):
        raise ValueError(f"image size must be positive whole numbers, got {w!r}x{h!r}")
    sw, sh = scaled_size(w, h, max_side)
    cw, ch = -(-sw // 4) * 4, -(-sh // 4) * 4
    pl, pt = (cw - sw) // 2, (ch - sh) // 2
    return Canvas(w, h, sw, sh, cw, ch, pl, cw - sw - pl, pt, ch - sh - pt)


def _scale_filter(max_side: int) -> str:
    """Scale to at most max_side in premultiplied alpha (so transparent pixels do not darken the edges), with
    area averaging. The commas inside the expressions are escaped for the filter parser."""
    s = f"min(1\\,{max_side}/max(iw\\,ih))"
    return (f"format=gbrap,premultiply=inplace=1,scale=w=max(1\\,trunc(iw*{s}+0.5)):h=max(1\\,trunc(ih*{s}+0.5))"
            f":flags=area,unpremultiply=inplace=1,format=rgba")


_PAM = re.compile(rb"P7\n((?:[A-Z_]+ [^\n]*\n)+)ENDHDR\n")


def parse_pam(data: bytes) -> np.ndarray:
    """An RGBA PAM image as (H, W, 4) uint8. ValueError for anything else."""
    m = _PAM.match(data)
    if not m:
        raise ValueError("ffmpeg gave no picture")
    hdr = dict(line.split(" ", 1) for line in m.group(1).decode("ascii", "replace").splitlines())
    try:
        w, h, depth, maxval = int(hdr["WIDTH"]), int(hdr["HEIGHT"]), int(hdr["DEPTH"]), int(hdr["MAXVAL"])
    except (KeyError, ValueError):
        raise ValueError("ffmpeg gave an unreadable picture header") from None
    body = data[m.end():]
    if depth != 4 or maxval != 255 or w < 1 or h < 1 or len(body) != w * h * 4:
        raise ValueError("ffmpeg gave a picture in an unexpected form")
    return np.frombuffer(body, np.uint8).reshape(h, w, 4).copy()


def decode_still(path, ffmpeg: str, max_side: int, info: Optional[im.VideoInfo] = None) -> np.ndarray:
    """The picture as straight (not premultiplied) RGBA, upright (EXIF orientation applied by ffmpeg), at most
    max_side on its longer side. A picture without an alpha channel comes back with alpha 255 everywhere."""
    check_max_side(max_side)
    info = info or im.probe(path, ffmpeg)
    if info.width * info.height > MAX_SOURCE_PIXELS:
        raise ValueError(f"image is too large: {info.width}x{info.height} pixels")
    vf = _scale_filter(max_side) if max(info.width, info.height) > max_side else "format=rgba"
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path), "-an", "-frames:v", "1", "-vf", vf,
           "-f", "image2pipe", "-c:v", "pam", "-"]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=300, stdin=subprocess.DEVNULL, **_NOWIN)
    except subprocess.TimeoutExpired:
        raise ValueError(f"decoding {Path(str(path)).name} timed out") from None
    if r.returncode != 0:
        tail = " ".join(r.stderr.decode("utf-8", "replace").split())[-300:]
        raise ValueError(f"cannot decode {Path(str(path)).name} as an image: {tail}")
    try:
        return parse_pam(r.stdout)
    except ValueError as e:
        raise ValueError(f"cannot decode {Path(str(path)).name} as an image: {e}") from None


def oriented_source_size(info: im.VideoInfo, decoded_w: int, decoded_h: int) -> Tuple[int, int]:
    """The source size as the viewer sees it. ffprobe reports the stored size, so when the decoded (upright)
    picture is turned relative to it (EXIF orientation 5 to 8), width and height are swapped."""
    w, h = info.width, info.height
    if (w > h) != (decoded_w > decoded_h) and w != h and decoded_w != decoded_h:
        return h, w
    return w, h


def pad_to_canvas(rgba: np.ndarray, canvas: Canvas) -> np.ndarray:
    """The picture centred on a fully transparent canvas of the canvas size."""
    if rgba.shape[:2] != (canvas.scaled_h, canvas.scaled_w):
        raise ValueError(f"picture is {rgba.shape[1]}x{rgba.shape[0]}, canvas expects "
                         f"{canvas.scaled_w}x{canvas.scaled_h}")
    out = np.zeros((canvas.height, canvas.width, 4), np.uint8)
    out[canvas.pad_top:canvas.pad_top + canvas.scaled_h, canvas.pad_left:canvas.pad_left + canvas.scaled_w] = rgba
    return out


def dilate_transparent(rgba: np.ndarray, iterations: int = DILATE_PIXELS) -> np.ndarray:
    """Give fully transparent pixels the colour of the nearest opaque-ish pixels, up to `iterations` pixels away.

    HAP stores straight alpha and compresses 4x4 blocks with two colour end points, so the (usually black) colour
    of transparent pixels inside a block drags the visible edge pixels toward it. Each round, every transparent
    pixel that has a coloured 8-neighbour takes the average of those neighbours. Alpha is never changed, and
    pixels that already have some alpha keep their colour. Pixels further than `iterations` stay as they were.
    """
    a = np.asarray(rgba)
    if a.ndim != 3 or a.shape[2] != 4 or a.dtype != np.uint8:
        raise ValueError("expected an (H, W, 4) uint8 array")
    out = a.copy()
    filled = a[..., 3] > 0
    if iterations <= 0 or filled.all() or not filled.any():
        return out
    h, w = filled.shape
    col = out[..., :3].astype(np.float32)
    for _ in range(int(iterations)):
        wgt = np.pad(filled.astype(np.float32), 1)
        cpad = np.pad(col * filled[..., None], ((1, 1), (1, 1), (0, 0)))
        num = np.zeros_like(col)
        den = np.zeros((h, w), np.float32)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if dy == 1 and dx == 1:
                    continue
                num += cpad[dy:dy + h, dx:dx + w]
                den += wgt[dy:dy + h, dx:dx + w]
        new = (~filled) & (den > 0)
        if not new.any():
            break
        col[new] = num[new] / den[new][:, None]
        filled = filled | new
    out[..., :3] = np.clip(np.rint(col), 0, 255).astype(np.uint8)
    out[a[..., 3] > 0, :3] = a[a[..., 3] > 0, :3]
    return out


def composite_on_backdrop(rgba: np.ndarray, backdrop: Tuple[int, int, int] = BACKDROP) -> np.ndarray:
    """The picture over a flat colour as (H, W, 3) uint8 (for the thumbnail)."""
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    bg = np.array(backdrop, np.float32)
    return np.clip(np.rint(rgba[..., :3] * a + bg * (1 - a)), 0, 255).astype(np.uint8)


def opaque_pixels(rgba: np.ndarray) -> np.ndarray:
    """(1, N, 3) uint8 of the pixels that are mostly opaque (alpha 128 or more), else of any visible pixel, else
    an empty array. For the palette: transparent areas must not vote."""
    px = rgba.reshape(-1, 4)
    sel = px[px[:, 3] >= 128]
    if len(sel) == 0:
        sel = px[px[:, 3] > 0]
    return sel[:, :3].reshape(1, -1, 3)
