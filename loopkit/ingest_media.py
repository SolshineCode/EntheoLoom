"""Reading outside videos for ingest: probe, decode to numpy through an ffmpeg pipe, thumbnail.

Everything here treats the source file as data: its path is only ever passed as an argument to ffmpeg/ffprobe.
Decoding drops audio and never duplicates or drops frames (passthrough frame timing), so a frame index means the
same thing for probe, analysis decode and full-resolution decode. Rotation metadata is not applied.
No imports from the rest of the project.
"""
import json
import math
import os
import re
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Iterator, NamedTuple, Optional, Tuple

import numpy as np

from . import beats as _beats

ANALYSIS_WIDTH = 160
_NOWIN = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


class VideoInfo(NamedTuple):
    width: int
    height: int
    fps: Fraction
    frames: Optional[int]
    duration: Optional[float]
    has_audio: bool


def _rate(text) -> Optional[Fraction]:
    try:
        r = _beats.fps_fraction(str(text))
    except (ValueError, OverflowError):
        return None
    return r


class DecodeError(RuntimeError, ValueError):
    """The decoder failed (or gave the wrong number of frames). Both a RuntimeError and, since a corrupt source is
    bad input, a ValueError."""


MAX_DIM = 16384


def _dim(v, what):
    if isinstance(v, str) and v.strip().isdigit():
        v = int(v)
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= MAX_DIM:
        raise ValueError(f"video stream has an unusable {what}: {v!r}")
    return v


def parse_ffprobe_json(text: str) -> VideoInfo:
    """VideoInfo from `ffprobe -of json -show_streams -show_format`. frames is None when the container has no count.

    Raises only ValueError, whatever the text holds.
    """
    try:
        d = json.loads(text)
    except (ValueError, TypeError):
        raise ValueError("ffprobe output is not JSON") from None
    if not isinstance(d, dict):
        raise ValueError("ffprobe output is not an object")
    streams = d.get("streams") or []
    if not isinstance(streams, list):
        raise ValueError("ffprobe streams is not a list")
    streams = [s for s in streams if isinstance(s, dict)]
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v is None:
        raise ValueError("no video stream")
    fps = _rate(v.get("avg_frame_rate")) or _rate(v.get("r_frame_rate"))  # still images report avg 0/0
    if fps is None:
        raise ValueError("video stream has no readable frame rate")
    width, height = _dim(v.get("width"), "width"), _dim(v.get("height"), "height")
    frames = v.get("nb_frames") or v.get("nb_read_frames")
    frames = int(frames) if isinstance(frames, str) and frames.isdigit() else None
    fmt = d.get("format")
    dur = None
    for src in (v.get("duration"), fmt.get("duration") if isinstance(fmt, dict) else None):
        try:
            x = float(src)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x) and x >= 0:
            dur = x
            break
    return VideoInfo(width, height, fps, frames, dur, any(s.get("codec_type") == "audio" for s in streams))


_DUR = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VID = re.compile(r"Stream #\S+.*?Video:.*?(?:,|\s)(\d{2,5})x(\d{2,5})(?:[\s,\[]|$)(.*)")
_FPS = re.compile(r"([\d.]+)\s*fps")
_TBR = re.compile(r"([\d.]+k?)\s*tbr")


def parse_ffmpeg_stderr(text: str) -> VideoInfo:
    """VideoInfo from the stderr of `ffmpeg -i file`. The frame count is an estimate, round(duration * fps)."""
    m = _VID.search(text)
    if not m:
        raise ValueError("no video stream found in ffmpeg output")
    w, h, rest = int(m.group(1)), int(m.group(2)), m.group(3)
    fm = _FPS.search(rest) or _TBR.search(rest)
    fps = _rate(fm.group(1)) if fm else None
    if fps is None:
        raise ValueError("no frame rate found in ffmpeg output")
    dm = _DUR.search(text)
    dur = int(dm.group(1)) * 3600 + int(dm.group(2)) * 60 + float(dm.group(3)) if dm else None
    frames = int(round(dur * float(fps))) if dur is not None else None
    return VideoInfo(w, h, fps, frames, dur, bool(re.search(r"Stream #\S+.*?Audio:", text)))


def ffprobe_path(ffmpeg: str) -> Optional[str]:
    """ffprobe sitting next to the given ffmpeg, if there is one."""
    d = Path(ffmpeg).parent
    for n in ("ffprobe.exe", "ffprobe"):
        if (d / n).is_file():
            return str(d / n)
    return None


def _run(cmd: list, timeout: float = 120.0) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, stdin=subprocess.DEVNULL, **_NOWIN)
    except subprocess.TimeoutExpired:
        raise ValueError(f"{Path(cmd[0]).name} timed out after {timeout:g} s on this file") from None


def probe(path, ffmpeg: str, use_ffprobe: bool = True) -> VideoInfo:
    """Size, rate, frame count, duration and audio presence. Prefers ffprobe beside ffmpeg, else parses `ffmpeg -i`.

    Raises ValueError for a missing or unreadable file or one with no video stream.
    """
    path = str(path)
    if not os.path.isfile(path):
        raise ValueError(f"not a file: {Path(path).name}")
    fp = ffprobe_path(ffmpeg) if use_ffprobe else None
    if fp:
        r = _run([fp, "-v", "error", "-of", "json", "-show_streams", "-show_format", path])
        if r.returncode != 0:
            raise ValueError(f"ffprobe failed: {(r.stderr or '').strip()[-300:]}")
        info = parse_ffprobe_json(r.stdout)
        if info.frames is None:
            r = _run([fp, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                      "stream=nb_read_frames", "-of", "json", path], timeout=600)
            try:
                n = json.loads(r.stdout)["streams"][0]["nb_read_frames"]
                info = info._replace(frames=int(n))
            except (ValueError, KeyError, IndexError, TypeError):
                pass  # no count: the caller copes with frames=None
        return info
    r = _run([ffmpeg, "-hide_banner", "-i", path])  # exits 1 ("no output file") but prints the stream list
    return parse_ffmpeg_stderr(r.stderr or "")


def analysis_size(width: int, height: int, target_width: int = ANALYSIS_WIDTH) -> Tuple[int, int]:
    """Size for low-resolution analysis: target width, same aspect, height rounded to an even number (at least 2)."""
    h = max(2, 2 * int(round(height * target_width / width / 2)))
    return target_width, h


def iter_frames(path, ffmpeg: str, size: Optional[Tuple[int, int]] = None, start: int = 0, count: Optional[int] = None,
                info: Optional[VideoInfo] = None) -> Iterator[np.ndarray]:
    """Decode frames `start` .. `start+count-1` (all after start if count is None) as (H, W, 3) uint8 RGB arrays.

    `size` is (width, height) to scale to (area averaging). Audio is dropped. Frame timing is passthrough, so frame
    indices are exact. Stops early (and kills ffmpeg) if the consumer stops iterating.
    """
    if start < 0 or (count is not None and count < 0):
        raise ValueError("start and count must not be negative")
    if count == 0:
        return
    if size is None:
        info = info or probe(path, ffmpeg)
        size = (info.width, info.height)
    w, h = int(size[0]), int(size[1])
    vf = []
    if start or count is not None:
        end = f":end_frame={start + count}" if count is not None else ""
        vf.append(f"trim=start_frame={start}{end}")
        vf.append("setpts=PTS-STARTPTS")
    vf.append(f"scale={w}:{h}:flags=area")
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path), "-an", "-vf", ",".join(vf),
           "-fps_mode", "passthrough"]
    if count is not None:
        cmd += ["-frames:v", str(count)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    nbytes = w * h * 3
    err = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err, **_NOWIN)
    got = 0
    try:
        while True:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            got += 1
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
        proc.stdout.close()
        rc = proc.wait(timeout=60)
        if rc != 0:  # also after some frames: a corrupt file must not give a silently short result
            err.seek(0)
            tail = " ".join(err.read().decode("utf-8", "replace").split())[-300:]
            raise DecodeError(f"ffmpeg decode failed after {got} frames: {tail}")
    finally:
        if proc.poll() is None:
            proc.kill()
        try:
            proc.stdout.close()
        except OSError:
            pass
        proc.wait()
        err.close()


def read_frames(path, ffmpeg: str, size: Optional[Tuple[int, int]] = None, start: int = 0, count: Optional[int] = None,
                info: Optional[VideoInfo] = None) -> np.ndarray:
    """iter_frames stacked into one (N, H, W, 3) uint8 array. N is smaller than `count` if the clip ends first."""
    frames = list(iter_frames(path, ffmpeg, size, start, count, info))
    if not frames:
        w, h = size or (0, 0)
        return np.zeros((0, h, w, 3), np.uint8)
    return np.stack(frames)


ANALYSIS_BUDGET = 256 << 20   # bytes the low-resolution copy of a source may take
MIN_ANALYSIS_WIDTH = 32


def analysis_width(frames: Optional[int], width: int, height: int, max_bytes: int = ANALYSIS_BUDGET,
                   target: int = ANALYSIS_WIDTH) -> int:
    """The analysis width (at most `target`) at which `frames` frames fit in max_bytes. ValueError if even
    MIN_ANALYSIS_WIDTH is too big: the source is too long to analyse in one piece."""
    if not frames or frames <= 0:
        return target
    w = target
    if frames * w * analysis_size(width, height, w)[1] * 3 > max_bytes:
        w = int(math.sqrt(max_bytes * width / (frames * 3.0 * height)))
        w = min(w, target)
        while w >= MIN_ANALYSIS_WIDTH and frames * w * analysis_size(width, height, w)[1] * 3 > max_bytes:
            w -= 1
    if w < MIN_ANALYSIS_WIDTH:
        raise ValueError(f"the source is too long to analyse in one piece ({frames} frames, "
                         f"{max_bytes >> 20} MiB budget): cut it shorter first")
    return w


def read_analysis(path, ffmpeg: str, width: int = ANALYSIS_WIDTH, info: Optional[VideoInfo] = None, start: int = 0,
                  count: Optional[int] = None, max_bytes: int = ANALYSIS_BUDGET) -> np.ndarray:
    """Frames `start`.. at low resolution (default 160 px wide, narrower for a very long source) for loop search.

    The frames go straight into one preallocated array (never a list that is then stacked, which doubles the
    peak), and the array never exceeds max_bytes. A 10 s 720p clip takes about a second.
    """
    info = info or probe(path, ffmpeg)
    known = None if info.frames is None else max(0, info.frames - start)
    if count is not None:
        known = count if known is None else min(known, count)
    w = analysis_width(known, info.width, info.height, max_bytes, width)
    size = analysis_size(info.width, info.height, w)
    per = size[0] * size[1] * 3
    cap_frames = max_bytes // per
    if known is None:
        known = min(cap_frames, 1024)
    buf = np.empty((max(known, 1), size[1], size[0], 3), np.uint8)
    got = 0
    for f in iter_frames(path, ffmpeg, size, start, count, info):
        if got == len(buf):
            if got >= cap_frames:
                raise ValueError(f"the source is too long to analyse in one piece (over {got} frames at "
                                 f"{size[0]} px wide, {max_bytes >> 20} MiB budget): cut it shorter first")
            buf = np.resize(buf, (min(cap_frames, got * 2), size[1], size[0], 3))
        buf[got] = f
        got += 1
    return buf[:got]


def write_thumbnail(frame: np.ndarray, ffmpeg: str, out, width: int = 320) -> None:
    """Write one (H, W, 3) uint8 frame as a JPEG `width` px wide (even height) by piping it through ffmpeg."""
    h, w = frame.shape[:2]
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-i", "-", "-frames:v", "1", "-vf", f"scale={width}:-2:flags=area", "-q:v", "3", str(out)]
    r = subprocess.run(cmd, input=np.ascontiguousarray(frame, np.uint8).tobytes(), capture_output=True, timeout=60,
                       **_NOWIN)
    if r.returncode != 0 or not Path(out).is_file():
        raise RuntimeError(f"thumbnail failed: {r.stderr.decode('utf-8', 'replace').strip()[-300:]}")
