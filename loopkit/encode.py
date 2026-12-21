"""Encoding loops with ffmpeg: find a usable build, build the command, and write raw frames to it.

HAP (hap, hap_q, hap_alpha) in a .mov is the library format. An all-intra H.264 .mp4 (tagged bt709, limited range)
is the fallback for machines whose ffmpeg has no HAP encoder. Frames go in as raw top-down uint8 RGB (RGBA for
hap_alpha) on stdin. HAP needs width and height divisible by 4, H.264 needs them even.

LoopWriter encodes to `<stem>.<pid>.partial<ext>` beside the final name and renames it into place only after a
clean finish, so a failed or aborted re-render never destroys an existing good clip. ffmpeg's stderr goes to a
temp file and its last 2 KB are put in the error message. ffmpeg is started only through a popen factory you pass
in, so tests never need a real encoder. This module does not decode, play back, or write sidecars.
"""
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterable, NamedTuple, Optional, Tuple

CODECS = ("hap", "hap_q", "hap_alpha", "h264_intra")
MAX_DIM = 16384
STDERR_TAIL = 2048
_NOWIN = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
_HAP_LINE = re.compile(r"^\s*V\S*\s+hap\s", re.M)


class FFmpegInfo(NamedTuple):
    path: Optional[str]
    hap: bool


def default_candidates() -> list:
    """System ffmpeg on PATH first, then the imageio-ffmpeg build if that package is importable."""
    out = [shutil.which("ffmpeg")]
    try:
        import imageio_ffmpeg
        out.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    return [c for c in out if c]


PROBE_TIMEOUT = 60       # seconds for one `-encoders` probe: a loaded machine can take far longer than a quiet one
PROBE_TRIES = 2          # one try and one retry when the probe times out
_found_cache: dict = {}  # tuple of default candidates -> FFmpegInfo, for the life of the process


def _probe(exe: str, run: Callable):
    """(ok, stdout, timed_out) of `exe -encoders`. A timeout is retried once; `timed_out` is True when every try timed out
    (ok is then False), so the caller can tell a slow machine from an ffmpeg that cannot run."""
    for _ in range(PROBE_TRIES):
        try:
            r = run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=PROBE_TIMEOUT, **_NOWIN)
        except subprocess.TimeoutExpired:
            continue
        except (OSError, subprocess.SubprocessError):
            return False, "", False
        return r.returncode == 0, r.stdout or "", False
    return False, "", True


def find_ffmpeg(candidates: Optional[Iterable[Optional[str]]] = None, run: Callable = subprocess.run) -> FFmpegInfo:
    """First candidate whose `-encoders` lists hap, else the first that runs at all, else FFmpegInfo(None, False).

    A probe that times out is tried once more with a long limit, so a loaded machine does not make a HAP build look
    like it has no HAP encoder. With the default candidates the answer is kept for the process, except when some probe
    timed out and no HAP build was found (a later call then probes again)."""
    key = None
    if candidates is None:
        cands = default_candidates()
        key = tuple(cands)
        if key in _found_cache:
            return _found_cache[key]
    else:
        cands = candidates
    first_ok, timed_out = None, False
    found = None
    for exe in cands:
        if not exe:
            continue
        ok, out, slow = _probe(exe, run)
        timed_out = timed_out or slow
        if not ok:
            continue
        if _HAP_LINE.search(out):
            found = FFmpegInfo(exe, True)
            break
        if first_ok is None:
            first_ok = exe
    if found is None:
        found = FFmpegInfo(first_ok, False)
    if key is not None and found.path is not None and (found.hap or not timed_out):
        _found_cache[key] = found
    return found


def _spec(codec: str) -> Tuple[str, str]:
    """(input pix_fmt, output extension) for a codec."""
    if codec not in CODECS:
        raise ValueError(f"unknown codec {codec!r}, expected one of {CODECS}")
    return ("rgba" if codec == "hap_alpha" else "rgb24"), (".mp4" if codec == "h264_intra" else ".mov")


def codec_ext(codec: str) -> str:
    """The container extension a codec must be written to."""
    return _spec(codec)[1]


def _check_size(size) -> Tuple[int, int]:
    if not (isinstance(size, (tuple, list)) and len(size) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in size)):
        raise ValueError(f"size must be (width, height) whole numbers, got {size!r}")
    w, h = size
    if not (1 <= w <= MAX_DIM and 1 <= h <= MAX_DIM):
        raise ValueError(f"bad size {size!r}")
    return w, h


def frame_bytes(size: Tuple[int, int], codec: str) -> int:
    """Bytes of one raw input frame."""
    w, h = _check_size(size)
    return w * h * (4 if _spec(codec)[0] == "rgba" else 3)


def _fps_arg(fps) -> str:
    if isinstance(fps, bool) or not isinstance(fps, (int, float, Fraction)):
        raise ValueError(f"fps must be a number, got {fps!r}")
    if isinstance(fps, Fraction):
        if fps <= 0:
            raise ValueError(f"bad fps {fps!r}")
        return str(fps.numerator) if fps.denominator == 1 else f"{fps.numerator}/{fps.denominator}"
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError(f"bad fps {fps!r}")
    return str(int(fps)) if float(fps).is_integer() else repr(float(fps))


def encode_cmd(ffmpeg: str, size: Tuple[int, int], fps, out, codec: str) -> list:
    """ffmpeg argument list: raw frames on stdin to `out`. Raises ValueError on a bad codec, size, fps or extension.

    Library clips never carry sound: the only input is the frame pipe and `-an` keeps any audio out of the file."""
    pix, ext = _spec(codec)
    w, h = _check_size(size)
    rate = _fps_arg(fps)
    out = str(out)
    if not out.lower().endswith(ext):
        raise ValueError(f"codec {codec} needs a {ext} output, got {out!r}")
    head = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}",
            "-framerate", rate, "-i", "-", "-an"]
    if codec == "h264_intra":
        if w % 2 or h % 2:
            raise ValueError(f"h264_intra needs even dimensions, got {w}x{h}")
        return head + ["-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
                       "-color_primaries", "bt709", "-color_trc", "bt709",
                       "-c:v", "libx264", "-g", "1", "-crf", "16", "-pix_fmt", "yuv420p", out]
    if w % 4 or h % 4:
        raise ValueError(f"HAP needs width and height divisible by 4, got {w}x{h}")
    return head + ["-c:v", "hap", "-format", codec, "-chunks", "8", "-compressor", "snappy", out]


def _retry(fn: Callable, tries: int = 10, delay: float = 0.05) -> None:
    """Run fn, retrying on PermissionError (Windows holds files briefly). Raises the last error."""
    for i in range(tries):
        try:
            return fn()
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(delay)


class LoopWriter:
    """Pipes exactly `frames` raw frames to ffmpeg. Refuses a wrong frame size, dtype or count.

    `popen` is a factory like subprocess.Popen. Use as a context manager: a clean exit closes (and raises if the
    frame count is short or ffmpeg failed), an exception aborts. Output goes to a .partial file and is renamed over
    the final name only on success, so any failure leaves an existing clip untouched.
    """

    def __init__(self, ffmpeg: str, out, size: Tuple[int, int], fps, codec: str, frames: int,
                 popen: Callable = subprocess.Popen, finish_timeout: float = 120.0):
        if not (isinstance(frames, int) and not isinstance(frames, bool) and frames > 0):
            raise ValueError(f"frames must be a positive whole number, got {frames!r}")
        self.out, self.size, self.codec, self.frames = Path(out), tuple(size), codec, frames
        self.partial = self.out.with_name(f"{self.out.stem}.{os.getpid()}.partial{self.out.suffix}")
        self.cmd = encode_cmd(ffmpeg, self.size, fps, self.partial, codec)  # validates everything first
        self.nbytes = frame_bytes(self.size, codec)
        self.shape = (self.size[1], self.size[0], self.nbytes // (self.size[0] * self.size[1]))
        self.finish_timeout = finish_timeout
        self.written, self.closed = 0, False
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self._err = tempfile.TemporaryFile()
        kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        try:
            self.proc = popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._err, **kw)
        except BaseException:
            self._err.close()
            raise

    def write(self, frame) -> None:
        if self.closed:
            raise ValueError("writer is closed")
        if self.written >= self.frames:
            raise ValueError(f"more than {self.frames} frames")
        if isinstance(frame, (bytes, bytearray, memoryview)):
            data = bytes(frame)
            if len(data) != self.nbytes:
                raise ValueError(f"frame size {len(data)} bytes, expected {self.nbytes}")
        else:
            if getattr(frame, "dtype", None) is None or str(frame.dtype) != "uint8":
                raise ValueError("frame must be uint8")
            if tuple(frame.shape) != self.shape:
                raise ValueError(f"frame size {tuple(frame.shape)}, expected {self.shape}")
            data = frame.tobytes()
        try:
            self.proc.stdin.write(data)
        except (BrokenPipeError, OSError) as e:
            tail = self._stderr_tail(wait=True)
            self.abort()
            raise RuntimeError(f"ffmpeg stopped accepting frames: {e}{tail}") from None
        self.written += 1

    def _stderr_tail(self, wait: bool = False) -> str:
        if wait:
            try:
                self.proc.wait(timeout=2)
            except Exception:
                pass
        try:
            self._err.flush()
            size = self._err.seek(0, 2)
            self._err.seek(max(0, size - STDERR_TAIL))
            text = self._err.read().decode("utf-8", "replace").strip()
        except (OSError, ValueError):
            return ""
        return f"\nffmpeg said: {text}" if text else ""

    def _finish(self) -> None:
        self.closed = True
        try:
            self.proc.stdin.close()
        except OSError:
            pass

    def _reap_and_clean(self) -> None:
        try:
            self.proc.kill()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)  # Windows keeps the file locked until the process has exited
        except Exception:
            pass
        try:
            _retry(self.partial.unlink)
        except FileNotFoundError:
            pass
        except OSError:
            pass

    def abort(self) -> None:
        """Kill the encoder and delete the partial output (never the final file). Safe to call at any time."""
        if self.closed:
            return
        self._finish()
        self._reap_and_clean()
        self._err.close()

    def close(self) -> None:
        if self.closed:
            return
        if self.written != self.frames:
            n = self.written
            self.abort()
            raise ValueError(f"only {n} of {self.frames} frames written")
        self._finish()
        try:
            rc = self.proc.wait(timeout=self.finish_timeout)
        except subprocess.TimeoutExpired:
            self._reap_and_clean()
            self._err.close()
            raise RuntimeError(f"ffmpeg timed out after {self.finish_timeout} s") from None
        if rc != 0:
            tail = self._stderr_tail()
            self._reap_and_clean()
            self._err.close()
            raise RuntimeError(f"ffmpeg exited with code {rc}{tail}")
        self._err.close()
        try:
            _retry(lambda: os.replace(self.partial, self.out))
        except OSError as e:
            self._reap_and_clean()
            raise RuntimeError(f"could not move the finished clip into place: {e}") from None

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            self.close()
        else:
            self.abort()
        return False
