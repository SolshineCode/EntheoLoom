# Copied from recorder.py (the project root, the engine's show recorder) on 2026-12-06 and adapted for Stage.
# Stage imports nothing from the root program; changes from the original are listed in the docstring below.
"""Stage recorder: the composed output (after the output flash limiter) to MP4, with the sound the analyser hears.

Pipeline (the render thread never waits on the encoder or on the GPU):
  render thread   Recorder.frame(readers) once per frame, right after the screen render. Picks a constant-frame-rate
                  slot for the frame from a monotonic clock (CFR, 30 or 60 fps). For a taken slot the capture
                  (FencedCapture) draws the compositor's final pass once more into its own RGBA8 target at the
                  recording size (letterboxed, so a 1080p recording is scaled on the GPU) and starts a fenced async
                  readback (stage.render.readback). Copies whose fence has passed are collected on later frames;
                  a copy the GPU has not finished stays in the ring, a full ring skips (counted), nothing waits.
  writer thread   VideoWriter: bounded queue (10 frames) -> raw RGB0 frames into ffmpeg's stdin. A full queue drops
                  the frame (counted) instead of blocking; gaps in the slot sequence are filled with the previous
                  frame, so the file stays exactly CFR and its length follows wall-clock time.
  audio thread    AudioSync places each captured block by its capture time: soft drift correction (a few samples at
                  a time) against the same monotonic clock (time.perf_counter), silence for device gaps, so audio
                  sample N is always within a few ms of video frame N * 48000 / fps.
  finalize        stop -> pad video + audio to the same length -> mux (ffmpeg -c:v copy, audio -> AAC 192k,
                  +faststart) -> <state_dir>/recordings/stage_YYYYmmdd_HHMMSS.mp4. Runs on its own thread.
                  The mux writes a temp file of this process's own (<name>.<pid>.muxing.mp4), the file is checked
                  (not empty; with ffprobe beside ffmpeg: readable and as long as the take) and only then renamed
                  and the parts removed. One process at a time per take: a lock file with a heartbeat, and a temp
                  file somebody still writes counts as held.

Why a temp PCM file muxed at stop instead of a second live ffmpeg input (named pipe)? On Windows a named pipe as a
second ffmpeg input deadlocks easily (ffmpeg reads inputs in lockstep, so a stalled audio pipe stalls the video pipe
and vice versa). A raw PCM file on disk cannot block anything and survives a crash. At stop the video is a stream
copy (seconds), but the whole audio track is encoded to AAC then, which is nearly all of the time a finish takes
(with `-aac_coder fast` roughly 80 s for an hour; see mux_cmd). The video part is fragmented MP4, so even a hard
kill leaves a playable file; the next start finalizes orphaned parts (Recorder.recover).

Exit (Recorder.close): a stop-time mux that is running gets MUX_WAIT seconds to end; after that it is killed and a
detached `python -m stage.recorder --finalize` does it again from the parts (the console says so and where the file
will be). Recovery and replay muxes are killed at exit, their parts stay for the next start.

Audio: ONE capture feeds both the analyser and the recorder. "input" subscribes to the tap list of Stage's
LoopbackSource (stage.audio), so the file holds exactly the sound the picture reacted to. With no capture running
(--no-audio) the audio track is silence; the recorder never opens a sound device of its own.

Replay buffer (default off): a second encoder writes 2 s MPEG-TS segments in a wrap-around set plus a RAM ring of
audio; "save_replay" concatenates the last N seconds into recordings/replay_*.mp4 (copy, no re-encode).

Commands: {"cmd": "rec", "op": "toggle" | "start" | "stop" | "set" | "save_replay" | "open_folder", ...settings}
  set: source output, fps 30|60, res native|1080p, audio off|input, quality draft|standard|high,
       replay bool, replay_s 5..120

Changes from the original: sources are just "output"; audio modes are off / input (the analyser's capture, via
TapSource) instead of laptop / mic with an own soundcard stream (SoundcardSource is left out); GLCapture (fixed
latency PBO ring) is replaced by FencedCapture over Stage's fenced readback, which also scales to 1080p on the GPU,
so the ffmpeg filter is only the vertical flip; files are named stage_*.mp4; Recorder.command raises ValueError for
a malformed command (the engine reports it); state() has no file listing (list_recordings serves the route); the
detached finisher runs as `python -m stage.recorder --finalize`.
"""
import collections
import json
import re
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

SR, CH = 48000, 2
SOURCES = ("output",)                                  # the composed output, after the flash limiter
FPS_CHOICES = (30, 60)
RES_CHOICES = ("native", "1080p")
AUDIO_MODES = ("off", "input")                         # input: the capture the analyser hears
QUALITIES = ("draft", "standard", "high")
REPLAY_MIN, REPLAY_MAX, SEG = 5, 120, 2
WARN_FREE, STOP_FREE = 2 * 2 ** 30, 500 * 2 ** 20
TOGGLE_DEBOUNCE = 0.5                                   # s: toggles closer than this are one bounce
OPS = ("toggle", "start", "stop", "set", "save_replay", "open_folder")
DEFAULTS = dict(source="output", fps=30, res="native", audio="input", quality="standard", replay=False, replay_s=30)
HD = (1920, 1080)
ENCODER_ORDER = ("h264_nvenc", "libx264", "h264_mf")
_WIN = sys.platform == "win32"
_FLAGS = (0x08000000 | 0x00004000) if _WIN else 0      # CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS


TAKE_MAX_S = 3600                    # the longest take of a fixed length (`rec start` with seconds)
CREDIT_LINES_MAX, CREDIT_LINE_MAX = 60, 240


# ----------------------------------------------------------------------------- command validation (server thread)
def validate_cmd(c):
    """Normalized copy of a {"cmd": "rec"} command; ValueError if malformed."""
    if not isinstance(c, dict) or c.get("cmd", c.get("type")) != "rec":
        raise ValueError("not a rec command")
    op = c.get("op")
    if op not in OPS:
        raise ValueError("unknown rec op")
    out = {"cmd": "rec", "type": "rec", "op": op}
    if op == "start":
        if "seconds" in c:                                   # a take of a fixed length: it stops by itself
            v = c["seconds"]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 < v <= TAKE_MAX_S:
                raise ValueError(f"bad seconds (a take of a fixed length lasts up to {TAKE_MAX_S} s)")
            out["seconds"] = float(v)
        if "credits" in c:                                   # credit lines, written beside the file as <name>.credits.txt
            v = c["credits"]
            if not isinstance(v, (list, tuple)) or len(v) > CREDIT_LINES_MAX:
                raise ValueError("bad credits (a list of text lines)")
            out["credits"] = [" ".join(x.split())[:CREDIT_LINE_MAX] for x in v if isinstance(x, str) and x.strip()]
    if op != "set":
        return out
    for key, allowed in (("source", SOURCES), ("res", RES_CHOICES), ("audio", AUDIO_MODES), ("quality", QUALITIES)):
        if key in c:
            if c[key] not in allowed:
                raise ValueError(f"bad {key}")
            out[key] = c[key]
    if "fps" in c:
        try:
            if isinstance(c["fps"], bool):
                raise TypeError
            f = float(c["fps"])
            fps = int(f)
            if fps != f:
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            raise ValueError("bad fps")
        if fps not in FPS_CHOICES:
            raise ValueError("bad fps")
        out["fps"] = fps
    if "replay" in c:
        if not isinstance(c["replay"], bool):                # "false" must not read as True
            raise ValueError("bad replay")
        out["replay"] = c["replay"]
    if "replay_s" in c:
        try:
            v = float(c["replay_s"])
        except (TypeError, ValueError):
            raise ValueError("bad replay_s")
        if not math.isfinite(v):
            raise ValueError("bad replay_s")
        out["replay_s"] = int(min(max(v, REPLAY_MIN), REPLAY_MAX))
    return out


# ----------------------------------------------------------------------------- ffmpeg helpers
def find_ffmpeg():
    """System ffmpeg (full build, NVENC) first, else the one bundled with imageio-ffmpeg."""
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    here = Path(__file__).resolve().parents[1] / ".venv" / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries"
    found = sorted(here.glob("ffmpeg*.exe")) if here.is_dir() else []
    return str(found[-1]) if found else None


_probe_cache = {}
_probe_lock = threading.Lock()
_PROBE_FLAGS = 0x08000000 if _WIN else 0     # CREATE_NO_WINDOW only: the start of a recording waits for the probe, so it must
                                             # not run at the low priority the encoder itself uses (a busy machine starves it)
PROBE_WAIT = 45                              # seconds one probe may take (a whole ffmpeg process start, slow when the machine is busy)
CACHE_FILE = ".encoders.json"
CACHE_VERSION = 1


def _ffmpeg_key(ffmpeg):
    """path|size|mtime of the ffmpeg executable, or None when it cannot be read (a name that is not a file)."""
    try:
        st = os.stat(ffmpeg)
        return f"{os.path.abspath(ffmpeg)}|{st.st_size}|{st.st_mtime_ns}"
    except (OSError, TypeError, ValueError):
        return None


def _read_cached_encoders(cache_dir, key, order):
    """The working encoders kept on disk for this exact ffmpeg build, or None. Anything odd (damaged file, an encoder name
    this program does not know, a list without NVENC) is ignored."""
    try:
        data = json.loads((Path(cache_dir) / CACHE_FILE).read_text(encoding="utf-8"))
        if data.get("version") != CACHE_VERSION:
            return None
        got = data["entries"][key]["encoders"]
        if (isinstance(got, list) and got and "h264_nvenc" in got and all(isinstance(e, str) and e in ENCODER_ORDER for e in got)
                and len(set(got)) == len(got)):
            return [e for e in order if e in got] or None
    except Exception:
        pass
    return None


def _write_cached_encoders(cache_dir, key, ok):
    try:
        d = Path(cache_dir)
        d.mkdir(parents=True, exist_ok=True)
        # one entry per build: an old build's entry is dropped, so the file never grows
        data = dict(version=CACHE_VERSION, entries={key: dict(encoders=list(ok))})
        tmp = d / f"{CACHE_FILE}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, d / CACHE_FILE)
    except Exception:
        pass


def probe_encoders(ffmpeg, popen=subprocess.Popen, order=ENCODER_ORDER, cache_dir=None):
    """The H.264 encoders that really work here (NVENC can be listed yet fail: old driver, sessions used up), in the
    order of preference. One probe at a time (a REC press during the start-up probe waits for it instead of probing
    NVENC twice), and only a result that includes NVENC is cached: a transient NVENC failure is probed again at the
    next start. With `cache_dir` the answer is also kept on disk, keyed by the ffmpeg executable's path, size and
    modification time, so the next start of the program does not launch ffmpeg for it at all.

    Why this was slow: every probe is a whole ffmpeg process start (a 100 MB full build, 2 to 7 s on this machine and
    more under load), and three of them ran one after another, at below-normal priority, on every start. They now run
    together, at normal priority, and a process that outlives its limit is killed."""
    if not ffmpeg:
        return []
    with _probe_lock:
        return _probe_locked(ffmpeg, popen, order, cache_dir)


def _probe_one(ffmpeg, enc, popen):
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=256x160:r=30:d=0.2",
           "-c:v", enc] + (["-pix_fmt", "yuv420p"] if enc == "libx264" else []) + ["-f", "null", "-"]
    p = None
    try:
        p = popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                  creationflags=_PROBE_FLAGS)
        return p.wait(timeout=PROBE_WAIT) == 0
    except Exception:
        if p is not None:
            try:
                p.kill()
            except Exception:
                pass
            try:
                p.wait(timeout=2)                         # reap it: no process handle left behind on Windows
            except Exception:
                pass
        return False


def _probe_locked(ffmpeg, popen, order, cache_dir=None):
    default = tuple(order) == tuple(ENCODER_ORDER)          # only a probe of the usual list is ever kept
    key = _ffmpeg_key(ffmpeg) if cache_dir is not None else None
    if ffmpeg in _probe_cache:
        hit = _probe_cache[ffmpeg]
        if default and key is not None and _read_cached_encoders(cache_dir, key, order) is None:
            _write_cached_encoders(cache_dir, key, hit)          # known in memory, not yet in this state folder
        return [e for e in order if e in hit]                    # a copy: a caller's edit cannot reach the cache
    if key is not None:
        hit = _read_cached_encoders(cache_dir, key, order)
        if hit is not None:
            if default:
                _probe_cache[ffmpeg] = list(hit)
            return list(hit)
    results = {}

    def work(enc):
        results[enc] = _probe_one(ffmpeg, enc, popen)

    threads = [threading.Thread(target=work, args=(enc,), daemon=True, name=f"rec-probe-{enc}") for enc in order]
    for t in threads:
        t.start()
    deadline = time.monotonic() + PROBE_WAIT + 5             # one deadline for them all (they run together)
    for t in threads:
        t.join(max(0.0, deadline - time.monotonic()))
    ok = [enc for enc in order if results.get(enc)]
    if "h264_nvenc" in ok and default:
        _probe_cache[ffmpeg] = list(ok)
        if key is not None:
            _write_cached_encoders(cache_dir, key, ok)
    return ok


def encoder_args(enc, quality, fps, gop=None):
    q = QUALITIES.index(quality) if quality in QUALITIES else 1
    g = str(int(gop or fps * 2))
    if enc == "h264_nvenc":
        cq = ("28", "23", "19")[q]
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq", cq, "-b:v", "0",
                "-maxrate", "60M", "-bufsize", "120M", "-g", g, "-bf", "0"]    # rgb0 in: NVENC converts on the GPU
    if enc == "h264_mf":
        br = ("6M", "12M", "24M")[q]
        return ["-c:v", "h264_mf", "-b:v", br, "-g", g, "-pix_fmt", "nv12"]
    crf = ("26", "21", "18")[q]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", crf, "-g", g, "-pix_fmt", "yuv420p"]


def letterbox(src, dst):
    """Largest even size of src's aspect that fits dst."""
    (w, h), (W, H) = src, dst
    s = min(W / w, H / h)
    return int(round(w * s / 2)) * 2, int(round(h * s / 2)) * 2


def encode_size(size, res):
    """The recording's frame size: the output's own size (even numbers, for yuv420) or 1920 x 1080."""
    if res == "1080p":
        return HD
    w, h = (max(2, int(v) // 2 * 2) for v in size)
    return w, h


def letterbox_rect(src, dst):
    """(x, y, w, h) of the largest rectangle of src's aspect centred in dst."""
    try:
        w, h = letterbox(src, dst)
    except (ZeroDivisionError, ValueError):
        w, h = dst
    w, h = min(max(w, 2), dst[0]), min(max(h, 2), dst[1])
    return (dst[0] - w) // 2, (dst[1] - h) // 2, w, h


def video_filter(size, res):
    """The capture is already at the recording size (scaled on the GPU): only the row order is fixed here."""
    return "vflip,setsar=1"                              # glReadPixels rows are bottom-up


def encode_cmd(ffmpeg, size, fps, enc, quality, res, out, segment=None):
    w, h = size
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "warning", "-nostats", "-y", "-f", "rawvideo", "-pix_fmt", "rgb0",
           "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "-", "-vf", video_filter(size, res)]
    if segment:
        wrap = segment
        cmd += encoder_args(enc, quality, fps, gop=fps * SEG)
        cmd += ["-force_key_frames", f"expr:gte(t,n_forced*{SEG})", "-f", "segment", "-segment_time", str(SEG),
                "-segment_wrap", str(wrap), "-segment_list", str(Path(out).parent / "list.csv"),
                "-segment_list_type", "csv", "-segment_list_size", str(wrap), "-reset_timestamps", "1",
                "-segment_format", "mpegts", str(out)]
    else:
        cmd += encoder_args(enc, quality, fps) + ["-movflags", "+frag_keyframe+empty_moov+default_base_moof", str(out)]
    return cmd


def mux_cmd(ffmpeg, video, pcm, out, pad=False, concat=False):
    """The video is copied; the whole audio track is encoded here (PCM -> AAC), which is nearly all of the time a
    finish takes. `-aac_coder fast` instead of the default two-loop search: measured 3.5 times faster on a 40 minute
    take (47 to 53 s instead of 181 s), and at 192 kbit/s not a quality risk for a show recording."""
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    cmd += (["-f", "concat", "-safe", "0", "-i", str(video)] if concat else ["-i", str(video)])
    if pcm:
        cmd += ["-f", "s16le", "-ar", str(SR), "-ac", str(CH), "-i", str(pcm), "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-aac_coder", "fast", "-b:a", "192k"]
        if pad:
            cmd += ["-af", "apad", "-shortest"]
    else:
        cmd += ["-map", "0:v:0", "-c:v", "copy"]
    return cmd + ["-movflags", "+faststart", str(out)]


# ----------------------------------------------------------------------------- CFR slot clock
class CFR:
    """Maps frame times (monotonic seconds) to constant-frame-rate slots: slot = nearest multiple of 1/fps.
    A slot already taken is a drop; skipped slots become duplicates in the writer."""

    def __init__(self, fps):
        self.fps, self.t0, self.last = int(fps), None, -1

    def start(self, t0):
        self.t0, self.last = t0, -1

    def slot(self, t):
        return int(math.floor((t - self.t0) * self.fps + 0.5))

    def take(self, t):
        if self.t0 is None:
            return None
        s = self.slot(t)
        if s <= self.last or s < 0:
            return None
        self.last = s
        return s


# ----------------------------------------------------------------------------- video writer thread
class VideoWriter(threading.Thread):
    """Frames -> encoder stdin. offer() never blocks; finish(n) pads to exactly n frames and closes stdin.

    due(): optional, the slot that should already be on disk by now (wall clock minus a lag). While no frames arrive
    (projector unplugged, window minimised, a long hitch) the writer keeps the file growing in real time with the
    last frame, so a long pause never turns into a burst of thousands of duplicates on resume. abort(): stop at once,
    no padding (crash / exit path); the fragmented MP4 written so far stays playable."""

    def __init__(self, proc, frame_bytes, maxq=10, due=None):
        super().__init__(daemon=True, name="rec-writer")
        self.proc, self.frame_bytes, self.due = proc, frame_bytes, due
        self._abort = False
        self.q = queue.Queue(maxq)
        self.next_slot, self.last = 0, None
        self.dropped = self.dups = self.written = 0
        self.error = None
        self.total = None
        self._finish = threading.Event()
        self.closed = False

    def offer(self, slot, data):
        if self.error or self._finish.is_set():
            return False
        try:
            self.q.put_nowait((slot, data))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def finish(self, total):
        self.total = total
        self._finish.set()

    def abort(self):
        self._abort = True
        self._finish.set()

    def _fill_to(self, slot):
        while self.next_slot < slot and not self._abort:
            self._write(self.last)
            self.dups += 1
            self.next_slot += 1

    def _write(self, data):
        self.proc.stdin.write(data)
        self.written += 1

    def run(self):
        try:
            while True:
                if self._abort:
                    break
                try:
                    slot, data = self.q.get(timeout=0.05)
                except queue.Empty:
                    if self._finish.is_set():
                        break
                    if self.due is not None and self.last is not None:
                        self._fill_to(self.due())       # nothing arriving: keep real time with the last frame
                    continue
                if slot < self.next_slot:
                    continue
                if self.last is None:
                    self.last = data
                self._fill_to(slot)
                if self._abort:
                    break
                self._write(data)
                self.last, self.next_slot = data, slot + 1
            if self.total is not None and self.last is not None and not self._abort:
                self._fill_to(self.total)
        except Exception as ex:                          # BrokenPipe / OSError / ValueError: the encoder died
            self.error = f"{type(ex).__name__}: {ex}"
            while True:                                  # release the queued frames
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    break
        finally:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
            self.closed = True


# ----------------------------------------------------------------------------- audio
class CountSink:
    """Test sink: counts samples (and how many were silence)."""

    def __init__(self):
        self.n = self.silence = 0

    def write(self, a):
        self.n += len(a)

    def write_silence(self, n):
        self.n += n
        self.silence += n

    def truncate(self, n):
        self.n = min(self.n, n)


class FileSink:
    """48 kHz stereo s16le raw PCM on disk."""

    def __init__(self, path):
        self.path = Path(path)
        self.f = open(self.path, "wb")
        self.n = 0

    def write(self, a):
        self.f.write(np.clip(a * 32767.0, -32768, 32767).astype("<i2").tobytes())
        self.n += len(a)

    def write_silence(self, n):
        while n > 0:
            k = min(n, SR)
            self.f.write(b"\0" * (k * CH * 2))
            self.n += k
            n -= k

    def truncate(self, n):
        if n < self.n:
            self.f.flush()
            self.f.truncate(n * CH * 2)
            self.f.seek(n * CH * 2)
            self.n = n

    def close(self):
        try:
            self.f.close()
        except Exception:
            pass


class RingSink:
    """The last `seconds` of audio in RAM, addressed by absolute sample index (replay buffer)."""

    def __init__(self, seconds, sr=SR, ch=CH):
        self.cap = int(seconds * sr)
        self.buf = np.zeros((self.cap, ch), dtype="f4")
        self.n = 0
        self.lock = threading.Lock()

    def write(self, a):
        with self.lock:
            total = len(a)
            a = a[-self.cap:]
            k, i = len(a), (self.n + total - len(a)) % self.cap
            first = min(k, self.cap - i)
            self.buf[i:i + first] = a[:first]
            if k > first:
                self.buf[:k - first] = a[first:]
            self.n += total

    def write_silence(self, n):
        while n > 0:
            k = min(n, self.cap)
            self.write(np.zeros((k, self.buf.shape[1]), dtype="f4"))
            n -= k

    def truncate(self, n):
        pass

    def read(self, start, end):
        out = np.zeros((max(0, end - start), self.buf.shape[1]), dtype="f4")
        with self.lock:
            lo, hi = max(start, self.n - self.cap, 0), min(end, self.n)
            if hi > lo:
                idx = np.arange(lo, hi) % self.cap
                out[lo - start:hi - start] = self.buf[idx]
        return out


def resample(a, n):
    """Linear-interpolation resample of one block to n samples: drift steering without a splice (no click on tonal
    material; the pitch bends by a few cents at most, see AudioSync)."""
    m = len(a)
    if n == m or m < 2 or n < 1:
        return a
    x = np.linspace(0.0, m - 1, n)
    return np.stack([np.interp(x, np.arange(m), a[:, c]) for c in range(a.shape[1])], axis=1).astype("f4")


def as_stereo(block):
    a = np.asarray(block, dtype="f4")
    if a.ndim == 1:
        a = a[:, None]
    if a.shape[1] == 1:
        a = np.repeat(a, 2, axis=1)
    elif a.shape[1] > 2:
        a = a[:, :2]
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


class AudioSync:
    """Places captured audio blocks on the recording's timeline (sample 0 = t0 on the monotonic clock).

    d = (t_arrival - t0) * sr - (pos + n) is how far the stream would be behind real time after this block. Delays
    only ever add to d, so the minimum of d over a one-second window is the honest clock error. A sound card's clock is off
    by 100 ppm or so: that is steered to zero by `bend` (0.2 percent, 4 cents: nobody hears it) and never by more. What is
    further out than `jump` s was put in the wrong place and is put right in one step:
      ahead    a block cannot come before it was heard, so the track IS too long: that much sound is left out at once, over
               a short crossfade. (A busy computer handed the start over late; the first `hold` s are kept back and placed
               by the least delayed block, but all of them may be late.)
      behind   may only be a stretch of late blocks, which needs nothing: a hole is worse to hear than sound that is a
               little out. Only when it is over `lost` s for `sure` windows on end were blocks lost: a hole of that length.
    A device gap (no block at all for `gap` s, seen by the next one or by tick) becomes silence. Blocks that come later and
    later, but come, are none: taken for one, a busy laptop's recording had a quarter second of silence every second."""

    FADE = 480                                             # samples of a crossfade

    def __init__(self, t0, sink, sr=SR, gap=0.25, soft=0.002, bend=0.002, hold=0.2, jump=0.03, lost=0.1, sure=5):
        self.t0, self.sink, self.sr = t0, sink, sr
        self.gap, self.soft, self.bend, self.jump, self.sure = gap * sr, soft * sr, bend, jump * sr, sure
        self.lost, self.quiet, self.last = lost * sr, gap, t0        # `last`: when the last block came
        self.pos, self.align = 0, True
        self.m_cur, self.m_win, self.win_t = math.inf, None, None
        self.silence = 0
        self.hold, self.held, self.held_n, self.held_t, self.first = hold, [], 0, 0.0, math.inf
        self.cut, self.over, self.behind = 0, [], 0        # samples to leave out, the sound that waits for it; windows behind

    def _place(self, t):
        """Write what was held back: its first sample goes where the least delayed block says."""
        if not self.held:
            return
        a, k = np.concatenate(self.held), int(round(self.first)) - self.pos
        self.held, self.held_n, self.first = [], 0, math.inf
        if k > 0:
            self._silence(k)
        a = a[max(0, -k):]                                 # from before the start, or already covered
        if len(a):
            self.sink.write(a)
            self.pos += len(a)
            self.align = False
            self._fresh(t)

    def _fresh(self, t):
        self.m_cur, self.m_win, self.win_t, self.behind = math.inf, None, t, 0

    def _leave_out(self, t):
        """Go on `cut` samples later in the sound, from the old place into the new one over FADE samples."""
        a, k, f = np.concatenate(self.over), self.cut, self.FADE
        self.cut, self.over = 0, []
        if len(a) >= k + f:
            up = np.linspace(0.0, 1.0, f, dtype="f4")[:, None]
            a = np.concatenate([a[:f] * (1.0 - up) + a[k:k + f] * up, a[k + f:]])
        self._write(a)
        self._fresh(t)

    def _hole(self, a, k, t):
        """`k` samples of silence before this block, faded on both sides."""
        f = min(self.FADE, len(a), k)
        up = np.linspace(0.0, 1.0, f, dtype="f4")[:, None]
        self._write(a[:f] * (1.0 - up))
        self._silence(k - f)
        self._write(np.concatenate([a[:f] * up, a[f:]]))
        self._fresh(t)

    def _write(self, a):
        if len(a):
            self.sink.write(a)
            self.pos += len(a)

    def _silence(self, n):
        n = int(n)
        if n > 0:
            self.sink.write_silence(n)
            self.pos += n
            self.silence += n

    def push(self, block, t):
        a = as_stereo(block)
        n = len(a)
        if n == 0:
            return
        came, self.last = t - self.last, t
        if self.held and t - self.held_t >= self.hold:
            self._place(t)
        if self.cut:
            self.over.append(a)
            waits = sum(map(len, self.over))
            self.cut = max(self.cut, int(round(self.pos + waits - (t - self.t0) * self.sr)))     # still catching up: further out
            if waits >= self.cut + self.FADE:
                self._leave_out(t)
            return
        d = (t - self.t0) * self.sr - (self.pos + n)
        if self.align or (d > self.gap and came > self.quiet):
            self.align = True
            if not self.held:
                self.held_t = t
            self.held.append(a)
            self.held_n += n
            self.first = min(self.first, (t - self.t0) * self.sr - self.held_n)
            return
        if d < -self.jump:
            self.cut, self.over = int(round(-d)), [a]
            return
        self.m_cur = min(self.m_cur, d)
        if self.win_t is None:
            self.win_t = t
        if t - self.win_t >= 1.0:
            self.m_win, self.m_cur, self.win_t = self.m_cur, math.inf, t
            self.behind = self.behind + 1 if self.m_win > self.lost else 0
            if self.behind >= self.sure:
                self._hole(a, int(round(self.m_win)), t)
                return
        if self.m_win is not None and abs(self.m_win) > self.soft:
            k = int(min(max(1, n * self.bend), abs(self.m_win)))
            k = k if self.m_win > 0 else -k                # behind: stretch this block by k samples; ahead: squeeze it
            a = resample(a, n + k)
            self.m_win -= k
            self.m_cur -= k
        self._write(a)

    def tick(self, now):
        """No audio at all for a while (device unplugged, nothing captured): keep the timeline moving with silence."""
        if self.held:
            if now - self.held_t < self.hold:
                return
            self._place(now)
        behind = (now - self.t0) * self.sr - self.pos
        if behind > self.gap * 1.2 and now - self.last > self.quiet:
            if self.cut:                                   # the device went while sound was waiting for a cut
                self._leave_out(now)
                behind = (now - self.t0) * self.sr - self.pos
            self._silence(behind - 0.1 * self.sr)
            self.align = True

    def finish(self, n_total):
        self._place(0.0)
        if self.cut:
            self._leave_out(0.0)
        if self.pos < n_total:
            self._silence(n_total - self.pos)
        elif self.pos > n_total:
            self.sink.truncate(n_total)
            self.pos = n_total


class _Tap:
    """A listener that must not wait for the analysis (stage.audio.LoopbackSource looks for `no_wait`). Equal to its function."""
    no_wait = True

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, block, t):
        self.fn(block, t)

    def __eq__(self, other):
        return self is other or self.fn == other

    __hash__ = None


class TapSource:
    """Subscribe to Stage's own capture thread (stage.audio.LoopbackSource.taps): one capture feeds both the analyser
    and the recorder, so what is heard in the file is what the picture reacted to. (The original's EngineTap.)"""

    def __init__(self, source):
        self.source, self.fns = source, []

    def add(self, fn):
        self.fns.append(fn)
        self.source.taps.append(_Tap(fn))

    def remove(self, fn):
        for lst in (self.fns, self.source.taps):
            try:
                lst.remove(fn)
            except ValueError:
                pass

    def close(self):
        for fn in list(self.fns):
            self.remove(fn)


class NullSource:
    """No capture is running (--no-audio): nothing arrives and AudioSync.tick keeps the track as silence."""

    def __init__(self, why=""):
        self.why = why

    def add(self, fn):
        pass

    def remove(self, fn):
        pass

    def close(self):
        pass


def default_audio_factory(mode, engine_audio=None):
    """engine_audio: Stage's LoopbackSource (or anything with a `taps` list), or None."""
    if engine_audio is not None and isinstance(getattr(engine_audio, "taps", None), list):
        rate = getattr(getattr(engine_audio, "analyzer", None), "sample_rate", SR)
        if rate == SR:
            return TapSource(engine_audio)
        return NullSource(f"the capture runs at {rate} Hz, the recorder needs {SR} Hz")
    return NullSource("no sound capture is running")


# ----------------------------------------------------------------------------- GPU capture (fenced readback ring)
class FencedCapture:
    """Async capture of the compositor's final pass. Chosen over the original's GLCapture because Stage already has
    a fenced readback ring (stage.render.readback) that never waits on the GPU even when it runs several frames
    behind (GLCapture maps after a fixed two-frame latency and would stall then), and drawing the final pass into
    our own target lets the GPU do the 1080p scaling.

    grab(((draw, src_size), (w, h)), t, tag): draw(fbo, size) runs the final pass into an RGBA8 target of (w, h),
    letterboxed to src_size's aspect; then a fenced copy starts. collect() returns (t, bytes, (w, h), tag) for every
    copy the GPU has finished, oldest first. One target and ring per recording size (at most two sizes kept)."""

    def __init__(self, ctx, ring=4, readback=None):
        self.ctx, self.ring = ctx, ring
        if readback is None:
            from .render.readback import Readback as readback
        self._rb_cls = readback
        self._t = collections.OrderedDict()
        self.created = collections.Counter()
        self.skipped = 0

    @property
    def pending(self):
        return any(getattr(t["rb"], "_busy", None) for t in self._t.values())

    def _target(self, size):
        t = self._t.get(size)
        if t is not None:
            self._t.move_to_end(size)
            return t
        tex = self.ctx.texture(size, 4)
        try:
            fbo = self.ctx.framebuffer([tex])
            rb = self._rb_cls(self.ctx, self.created, size, ring=self.ring)
        except Exception:
            tex.release()
            raise
        t = self._t[size] = dict(tex=tex, fbo=fbo, rb=rb, vp=None)
        while len(self._t) > 2:
            _, old = self._t.popitem(last=False)
            self._free(old)
        return t

    @staticmethod
    def _free(t):
        for k in ("rb", "fbo", "tex"):
            try:
                t[k].release()
            except Exception:
                pass

    def grab(self, reader, t, tag=None):
        (draw, src), (w, h) = reader
        w, h = int(w), int(h)
        if w <= 0 or h <= 0 or int(src[0]) <= 0 or int(src[1]) <= 0:
            return False
        tg = self._target((w, h))
        fbo = tg["fbo"]
        vp = letterbox_rect(src, (w, h))
        if vp != tg["vp"]:                                  # bars stay black until the aspect changes
            fbo.viewport = (0, 0, w, h)
            fbo.clear(0.0, 0.0, 0.0, 1.0)
            tg["vp"] = vp
        fbo.viewport = vp
        try:
            draw(fbo, (vp[2], vp[3]))
        finally:
            fbo.viewport = (0, 0, w, h)
        if not tg["rb"].start(fbo, (t, tag), viewport=(0, 0, w, h)):
            self.skipped += 1
            return False
        return True

    def collect(self, force=False):
        """force: the exit path, where waiting for the GPU once is fine (ctx.finish), so the last copies go in."""
        if force:
            try:
                self.ctx.finish()
            except Exception:
                pass
        out = []
        for size, tg in self._t.items():
            for (t, tag), data in tg["rb"].poll():
                out.append((t, data, size, tag))
        out.sort(key=lambda x: x[0])
        return out

    def release(self):
        for t in self._t.values():
            self._free(t)
        self._t.clear()


# ----------------------------------------------------------------------------- parts dir -> finished MP4
LOCK_NAME, LOCK_STALE = "finalizing.lock", 30.0
MUX_WAIT = 1.5                                          # s: what an exit waits for a stop-time mux that is running


def index_add(folder, name, secs, s):
    p = Path(folder) / ".index.json"
    try:
        idx = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        idx = {}
    idx[name] = dict(secs=round(float(secs or 0), 2), fps=s.get("fps"), source=s.get("source"), audio=s.get("audio"))
    try:
        p.write_text(json.dumps(idx), encoding="utf-8")
    except Exception:
        pass


MUX_TMP = ".muxing.mp4"
_TMP_TAIL = re.compile(r"^(?:[.][0-9]+)?[.]muxing[.]mp4$")


def mux_tmp(out):
    """The temp file THIS process muxes `out` into: two processes on the same take never write the same file."""
    out = Path(out)
    return out.with_name(f"{out.stem}.{os.getpid()}{MUX_TMP}")


def other_tmps(out):
    """Temp files for `out` that are not this process's own (another Stage, a detached finisher, an orphaned ffmpeg,
    or the fixed name used before 2026-12-10)."""
    out = Path(out)
    mine, found = mux_tmp(out).name, []
    try:
        for p in out.parent.iterdir():
            if p.name.startswith(out.stem) and p.name != mine and _TMP_TAIL.match(p.name[len(out.stem):]):
                found.append(p)
    except OSError:
        pass
    return found


def _recent(p, now=None):
    try:
        return (now or time.time()) - p.stat().st_mtime < LOCK_STALE
    except OSError:
        return False


def probe_duration(ffmpeg, path):
    """(checked, seconds): what ffprobe (the one beside this ffmpeg) says about a finished file. (False, None) when it
    cannot be asked (no ffprobe there, it did not start, it took too long); (True, None) when it ran and could not
    read the file. Reads the index only: tens of milliseconds, whatever the length."""
    try:
        exe = Path(ffmpeg)
        probe = exe.with_name("ffprobe" + exe.suffix)
        if not exe.is_absolute() or not probe.is_file():
            return False, None
        r = subprocess.run([str(probe), "-v", "error", "-show_entries", "format=duration", "-of",
                            "default=noprint_wrappers=1:nokey=1", str(path)], stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30, creationflags=_PROBE_FLAGS)
    except Exception:
        return False, None
    try:
        d = float(r.stdout.decode("ascii", "replace").strip()) if r.returncode == 0 else None
    except ValueError:
        d = None
    return True, (d if d is not None and math.isfinite(d) else None)


def check_output(ffmpeg, path, expect=None):
    """None when the muxed file may be published, else what is wrong with it. Always: it exists and is not empty.
    With ffprobe: it can be read, has a length, and that length is the expected one (within 1 s or 2 %)."""
    try:
        if Path(path).stat().st_size <= 0:
            return "the file is empty"
    except OSError:
        return "no file was written"
    checked, secs = probe_duration(ffmpeg, path)
    if not checked:
        return None
    if secs is None or secs <= 0.0:
        return "the file cannot be read back"
    if expect and abs(secs - expect) > max(1.0, 0.02 * expect):
        return f"the file is {secs:.1f} s long, the recording was {expect:.1f} s"
    return None


def run_mux(ffmpeg, popen, video, pcm, out, logpath, pad=False, concat=False, procs=None, log=print, expect=None):
    """ffmpeg mux into this process's own temp file (mux_tmp), check it (check_output; expect: the length in seconds,
    when known), then rename. procs: a list the running process is put in (so an exit can kill it). False on any
    failure; never touches the inputs."""
    if not ffmpeg:
        return False
    out = Path(out)
    tmp = mux_tmp(out)
    try:
        with open(logpath, "ab") as lg:
            p = popen(mux_cmd(ffmpeg, video, pcm, tmp, pad=pad, concat=concat), stdin=subprocess.DEVNULL,
                      stdout=subprocess.DEVNULL, stderr=lg, creationflags=_FLAGS)
            if procs is not None:
                procs.append(p)
            try:
                rc = p.wait(timeout=3600)
            finally:
                if procs is not None and p in procs:
                    procs.remove(p)
        if rc == 0:
            bad = check_output(ffmpeg, tmp, expect)
            if bad is None:
                os.replace(tmp, out)
                return True
            log(f"[rec] {out.name} not published: {bad}")
    except Exception as ex:
        log(f"[rec] mux error: {ex}")
    try:
        tmp.unlink()
    except OSError:
        pass
    return False


def _lock_fresh(d):
    return _recent(Path(d) / LOCK_NAME)


def _take_lock(lock):
    """Create the lock file; False when another process made it first. A lock that cannot be written at all (a
    read-only folder) does not stop the work, as before."""
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    except OSError:
        return True
    try:
        os.write(fd, str(os.getpid()).encode("ascii"))
    finally:
        os.close(fd)
    return True


_SAFE_MP4 = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._()-]{0,150}[.]mp4$", re.I)


def safe_output_name(name, fallback, folder):
    """meta.json is a file on disk and may be damaged or planted: the output name taken from it must be a plain
    .mp4 file name that lands directly inside `folder` (no path, no drive, no "..", no odd characters). Anything
    else falls back to the parts folder's own name (made safe the same way)."""
    folder = Path(folder)
    for cand in (name, fallback, "recovered.mp4"):
        if not isinstance(cand, str) or not _SAFE_MP4.match(cand) or ".." in cand or Path(cand).name != cand:
            continue
        try:
            if (folder / cand).resolve().parent == folder.resolve():
                return cand
        except OSError:
            continue
    return "recovered.mp4"


def finalize_parts(parts, ffmpeg, popen=subprocess.Popen, disk_free=None, log=print, procs=None, wait_lock=0.0):
    """Turn one sealed (or crash-left) parts dir into recordings/<name>.mp4. Returns (status, message, secs).

    status: "ok" (the MP4 is written and checked, the parts dir removed), "busy" (another process is finalizing it), "nospace"
    (the mux needs a full extra copy: parts kept), "failed" (parts kept, retried at the next start), "empty" (nothing
    worth keeping, dir removed). Audio is never deleted unless it made it into an MP4."""
    parts = Path(parts)
    folder = parts.parent.parent
    try:
        meta = json.loads((parts / "meta.json").read_text(encoding="utf-8"))
    except Exception:
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    for k in ("fps", "frames", "mux_failed"):               # numbers only: a planted string must not crash recovery
        if not isinstance(meta.get(k), (int, float)) or isinstance(meta.get(k), bool) or not meta[k] == meta[k] or meta[k] < 0:
            meta.pop(k, None)
    name = safe_output_name(meta.get("name"), f"{parts.name}.mp4", folder)
    end = time.time() + wait_lock
    # Held: a fresh lock (its owner's heartbeat), or a temp file for this take that somebody wrote to lately (an
    # ffmpeg that outlived its Stage has no heartbeat, but its file still grows).
    while _lock_fresh(parts) or any(_recent(p) for p in other_tmps(folder / name)):
        if time.time() >= end:
            return "busy", f"{parts.name} is being finalized by another process", 0.0
        time.sleep(min(0.5, max(0.05, end - time.time())))
    video, pcm = parts / "video.mp4", parts / "audio.pcm"
    vsize = video.stat().st_size if video.exists() else 0
    asize = pcm.stat().st_size if pcm.exists() else 0
    if vsize == 0:
        if asize > 0:
            return "failed", f"{name}: no video, audio kept in {parts}", 0.0
        shutil.rmtree(parts, ignore_errors=True)
        return "empty", f"{name}: nothing recorded", 0.0
    need = vsize + asize // 8 + 200 * 2 ** 20                # the mux writes a full copy of the video (+ AAC)
    try:
        free = (disk_free or (lambda p: shutil.disk_usage(p).free))(folder)
    except Exception:
        free = None
    if free is not None and free < need:
        return "nospace", (f"{name}: not enough disk to finish ({free / 2 ** 30:.1f} GB free, needs "
                           f"{need / 2 ** 30:.1f} GB); parts kept in {parts}, finished at the next start"), 0.0
    lock = parts / LOCK_NAME
    stop = threading.Event()

    def beat():                                             # heartbeat: recover() in another process waits on it
        while not stop.wait(5.0):
            try:
                os.utime(lock)
            except OSError:
                pass
    try:
        lock.unlink()                                       # a stale one (checked above): its owner is gone
    except OSError:
        pass
    if not _take_lock(lock):
        return "busy", f"{parts.name} is being finalized by another process", 0.0
    th = threading.Thread(target=beat, daemon=True)
    th.start()
    try:
        fps = meta.get("fps") or 30
        secs = (meta["frames"] / fps) if meta.get("frames") else 0.0
        use_pcm = pcm if meta.get("audio", asize > 0) and asize > 0 else None
        out = folder / name
        for p in other_tmps(out):                           # nobody writes them any more and nobody will use them
            try:
                p.unlink()
            except OSError:
                pass
        ok = run_mux(ffmpeg, popen, video, use_pcm, out, parts / "ffmpeg.log", pad=not meta.get("sealed"),
                     procs=procs, log=log, expect=secs or None)
        if ok:                                              # only now (the MP4 was checked) may the parts go
            stop.set()
            shutil.rmtree(parts, ignore_errors=True)
            index_add(folder, name, secs, meta)
            return "ok", f"saved {name} ({secs:.0f} s, {out.stat().st_size / 2 ** 20:.0f} MB)", secs
        meta["mux_failed"] = int(meta.get("mux_failed", 0)) + 1
        try:
            (parts / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        except OSError:
            pass
        return "failed", f"{name}: could not write the MP4; parts (video + audio) kept in {parts}, retried at the next start", secs
    finally:
        stop.set()
        try:
            lock.unlink()
        except OSError:
            pass


def spawn_finalizer(parts):
    """Finish a sealed recording in a detached process, so the show window can close at once."""
    flags = (0x00000008 | 0x00000200 | 0x08000000 | 0x00004000) if _WIN else 0  # DETACHED | NEW_GROUP | NO_WINDOW | BELOW_NORMAL
    return subprocess.Popen([sys.executable, "-m", "stage.recorder", "--finalize", str(Path(parts).resolve())],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=flags, close_fds=True, cwd=str(Path(__file__).resolve().parents[1]))


def list_recordings(folder, n=20):
    """The newest n finished recordings in folder: [{name, bytes, mb, secs, mtime}], newest first. secs comes from
    the folder's .index.json (written when a recording is finished) and is None for a file it does not know."""
    folder = Path(folder)
    try:
        idx = json.loads((folder / ".index.json").read_text(encoding="utf-8"))
        if not isinstance(idx, dict):
            idx = {}
    except Exception:
        idx = {}
    rows = []
    try:
        for p in folder.glob("*.mp4"):
            if p.name.endswith(MUX_TMP):
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            rows.append((st.st_mtime, p.name, st.st_size))
    except OSError:
        pass
    rows.sort(reverse=True)
    out = []
    for mtime, name, size in rows[:max(0, int(n))]:
        secs = (idx.get(name) or {}).get("secs") if isinstance(idx.get(name), dict) else None
        out.append(dict(name=name, bytes=size, mb=round(size / 2 ** 20, 1),
                        secs=secs if isinstance(secs, (int, float)) and not isinstance(secs, bool) else None,
                        mtime=round(mtime, 3)))
    return out


# ----------------------------------------------------------------------------- one output (file or replay ring)
class Session:
    def __init__(self, rec, settings, kind="file"):
        self.rec, self.kind = rec, kind
        self.s = dict(settings)
        self.fps, self.source = int(self.s["fps"]), self.s["source"]
        self.size = encode_size(rec._sizes.get(self.source) or rec.program_size, self.s["res"])   # fixed for the take
        self.cfr = CFR(self.fps)
        self.ready = self.failed = self.stopping = self.done = self.sealed = False
        self.handoff = False                                 # exit: a detached process / the next start finishes it
        self.error = None
        self.writer = self.proc = self.sync = self.audio = self.sink = self.log = None
        self.t0 = self.t_end = None
        self.size_skips = self.cap_skips = 0
        self.blocks = collections.deque()
        self.threads = []
        self.mux_procs = []
        self.frames = 0
        self._lock = threading.Lock()
        self._late_stop = False
        stamp = time.strftime("%Y%m%d_%H%M%S")
        if kind == "file":
            self.name = f"stage_{stamp}.mp4"
            n, k = self.name, 1
            while (rec.dir / n).exists() or (rec.dir / ".parts" / Path(n).stem).exists():
                k += 1
                n = f"stage_{stamp}_{k}.mp4"
            self.name = n
            self.parts = rec.dir / ".parts" / Path(self.name).stem
            self.video = self.parts / "video.mp4"
        else:                                                # each replay ring has its own folder (M3)
            rec._replay_n += 1
            self.name = "replay"
            self.parts = rec.dir / ".replay" / f"{stamp}_{os.getpid()}_{rec._replay_n}"
            self.video = self.parts / "seg%03d.ts"
        self.pcm = self.parts / "audio.pcm"
        self.with_audio = self.s["audio"] != "off"

    # -- start (render thread, or a starter thread)
    def start(self):
        rec = self.rec
        try:
            self.parts.mkdir(parents=True, exist_ok=True)
            encs = rec.encoders if rec.encoders is not None else probe_encoders(rec.ffmpeg, rec.popen, cache_dir=rec.dir)
            if not rec.ffmpeg or not encs:
                raise RuntimeError("no working ffmpeg H.264 encoder found")
            wrap = (int(self.s["replay_s"]) // SEG + 4) if self.kind == "replay" else None
            self.log = open(self.parts / "ffmpeg.log", "ab")
            black, why = None, None
            for enc in encs:                                 # an encoder that fails to open: the next one (Stage)
                self.encoder = enc
                cmd = encode_cmd(rec.ffmpeg, self.size, self.fps, enc, self.s["quality"], self.s["res"],
                                 self.video, segment=wrap)
                self.proc = rec.popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log,
                                      creationflags=_FLAGS)
                try:
                    black = self._prime()
                    break
                except Exception as ex:
                    why = f"{enc}: {ex}"
                    rec._log(f"[rec] encoder {enc} did not open ({ex}); trying the next one")
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
            if black is None:
                raise RuntimeError(f"no encoder would open ({why})")
            if self.kind == "file":
                self._write_meta()
            lag = max(1, int(self.fps * 0.5))
            self.writer = VideoWriter(self.proc, self.size[0] * self.size[1] * 4,
                                      due=lambda: self.cfr.slot(rec.clock()) - lag)
            self.writer.last, self.writer.next_slot, self.writer.written = black, 1, 1   # the primer is slot 0
            self.writer.start()
            self.t0 = rec.clock() - 1.0 / self.fps               # so the first real frame lands in slot 1
            self.cfr.start(self.t0)
            if self.with_audio:
                self.sink = FileSink(self.pcm) if self.kind == "file" else RingSink(int(self.s["replay_s"]) + 3 * SEG + 6)
                self.sync = AudioSync(self.t0, self.sink)
                self.audio = rec.audio_factory(self.s["audio"], engine_audio=rec.engine_audio)
                self.audio.add(self._on_audio)
                th = threading.Thread(target=self._audio_loop, daemon=True, name="rec-audio-sync")
                th.start()
                self.threads.append(th)
            with self._lock:
                self.ready = True
                late = self._late_stop
            if late:
                self._begin_finalize()
        except Exception as ex:
            self.failed, self.error = True, f"could not start: {ex}"
            self.stopping = self.done = True
            self._close_audio()
            try:
                if self.proc is not None:
                    self.proc.kill()
            except Exception:
                pass

    def _prime(self):
        """(Stage) Write one black frame, then wait (bounded by rec.warmup) for the muxer's header, which ffmpeg writes
        only once the encoder is open. Opening NVENC takes about a second; frames offered meanwhile used to overflow
        the writer's queue and became repeated frames at the start of every take. Returns the black frame (slot 0)."""
        black = bytes(self.size[0] * self.size[1] * 4)
        self.proc.stdin.write(black)
        try:
            self.proc.stdin.flush()
        except Exception:
            pass
        probe = self.video if self.kind == "file" else self.parts / "seg000.ts"
        end = time.monotonic() + self.rec.warmup
        while time.monotonic() < end:
            rc = self.proc.poll()
            if rc is not None:
                raise RuntimeError(f"ffmpeg exited ({rc})")
            try:
                if probe.exists() and (self.kind != "file" or probe.stat().st_size > 0):
                    return black
            except OSError:
                pass
            time.sleep(0.01)
        return black                                         # no header yet: go on, the queue absorbs what it can

    def _write_meta(self, **extra):
        d = dict(name=self.name, audio=self.with_audio, fps=self.fps, source=self.source, res=self.s["res"],
                 encoder=getattr(self, "encoder", None), size=list(self.size), started=time.time())
        d.update(extra)
        try:
            (self.parts / "meta.json").write_text(json.dumps(d), encoding="utf-8")
        except OSError:
            pass

    def _on_audio(self, block, t):                       # capture thread: just queue it
        if not self.stopping:
            self.blocks.append((block, t))

    def _audio_loop(self):
        while True:
            fin = self.stopping
            while self.blocks:
                b, t = self.blocks.popleft()
                if self.t_end is not None and t > self.t_end + 0.5:
                    continue
                try:
                    self.sync.push(b, t)
                except Exception as ex:
                    self.rec._log(f"[rec] audio block dropped: {ex}")
            if fin:
                break
            try:
                self.sync.tick(self.rec.clock())
            except Exception:
                pass
            time.sleep(0.02)

    def _close_audio(self):
        if self.audio is not None:
            try:
                self.audio.remove(self._on_audio)
                self.audio.close()
            except Exception:
                pass

    # -- per frame (render thread)
    def offer(self, slot, data, size):
        if not self.ready or self.stopping:
            return
        if tuple(size) != self.size or len(data) != self.size[0] * self.size[1] * 4:
            self.size_skips += 1                         # a capture of another size: hold the last frame
            if self.size_skips == 1:
                self.rec.notice("frame size changed mid-recording: holding the last frame", "warn")
            return
        self.writer.offer(slot, data)

    def dead(self):
        if not self.ready or self.stopping:
            return None
        if self.writer.error:
            return self.writer.error
        try:
            rc = self.proc.poll()
        except Exception:
            rc = None
        if rc is not None:
            return f"ffmpeg exited ({rc})"
        return None

    def elapsed(self):
        if self.t0 is None:
            return 0.0
        return max(0.0, (self.t_end if self.t_end is not None else self.rec.clock()) - self.t0)

    def part_bytes(self):
        try:
            if self.kind == "file":
                return self.video.stat().st_size + (self.pcm.stat().st_size if self.pcm.exists() else 0)
        except OSError:
            pass
        return 0

    def mb(self):
        try:
            if self.kind == "file":
                return self.video.stat().st_size / 2 ** 20
        except OSError:
            pass
        return 0.0

    # -- stop (render thread) -> seal + publish (own thread)
    def stop(self, error=None):
        with self._lock:
            if self.stopping:
                return
            self.stopping = True
            if error:
                self.error = error
            self.t_end = self.rec.clock()
            if self.failed:
                self.done = True
                return
            if not self.ready:
                self._late_stop = True                     # still starting: start() finalizes when it is up
                return
        self._begin_finalize()

    def _begin_finalize(self):
        t_end = self.t_end if self.t_end is not None else self.rec.clock()
        self.total = max(self.cfr.last + 1, int(round((t_end - self.t0) * self.fps)), 1)
        self.writer.finish(self.total)
        th = threading.Thread(target=self._finalize, daemon=True, name="rec-finalize")
        th.start()
        self.threads.append(th)

    def seal(self, timeout=60.0, abort=False):
        """Close the encoder and the audio file, pad audio to the video, note the frame count in meta.json.
        Bounded: a hung encoder is killed after `timeout`; abort = no padding (exit / crash path)."""
        if self.sealed or self.writer is None:
            return
        if abort:
            self.writer.abort()
        self.writer.join(timeout)
        if self.writer.is_alive():
            self.writer.abort()
            try:
                self.proc.kill()                           # unblocks a write stuck in the pipe
            except Exception:
                pass
            self.writer.join(2.0)
        try:
            self.proc.wait(timeout=max(1.0, timeout / 4))
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        self.frames = max(self.writer.next_slot, 1)
        for th in self.threads:
            if th is not threading.current_thread() and th.name == "rec-audio-sync":
                th.join(min(10.0, timeout))
        self._close_audio()
        if self.sync is not None:
            try:
                self.sync.finish(self.frames * SR // self.fps)
            except Exception:
                pass
            if isinstance(self.sink, FileSink):
                self.sink.close()
        try:
            self.log.close()
        except Exception:
            pass
        if self.kind == "file":
            self._write_meta(frames=self.frames, sealed=True, dropped=self.writer.dropped)
        self.sealed = True

    def _finalize(self):
        rec = self.rec
        try:
            self.seal(60.0)
            if self.kind == "replay":
                shutil.rmtree(self.parts, ignore_errors=True)    # only this ring's own folder
                return
            if self.handoff:
                return
            status, msg, secs = finalize_parts(self.parts, rec.ffmpeg, rec.popen, rec.disk_free, rec._log,
                                               procs=self.mux_procs)
            if self.handoff and status != "ok":
                return                                         # exit killed the mux: a detached finalizer retries
            rec._recent_t = -1e9
            if status == "ok":
                if self.writer.dropped:
                    msg += f", {self.writer.dropped} frames dropped (encoder behind)"
                if self.error:
                    rec.notice(f"recording stopped: {self.error}; {msg}", "error")
                else:
                    rec.notice(msg, "info")
            else:
                pre = f"recording stopped: {self.error}; " if self.error else ""
                rec.notice(pre + msg, "error" if self.error or status == "nospace" else "warn")
        except Exception as ex:
            rec.notice(f"finalize failed: {ex} (parts kept in {self.parts})", "error")
        finally:
            w = self.writer
            if w is not None and not w.is_alive():
                w.last = None                              # a whole raw frame (33 MB at 4K): not kept with the session
            self.done = True


# ----------------------------------------------------------------------------- the recorder
class Recorder:
    def __init__(self, out_dir, ffmpeg=None, popen=subprocess.Popen, clock=time.perf_counter, capture=None,
                 encoders=None, audio_factory=default_audio_factory, engine_audio=None, persist=True,
                 start_async=True, program_size=(1280, 720), disk_free=None, log=print, spawn=None, warmup=5.0):
        self.dir = Path(out_dir)
        self.ffmpeg = ffmpeg if ffmpeg is not None else find_ffmpeg()
        self.popen, self.clock, self.capture = popen, clock, capture
        self.encoders = encoders
        self.audio_factory, self.engine_audio = audio_factory, engine_audio
        self.persist, self.start_async = persist, start_async
        self.program_size = tuple(program_size)
        self.disk_free = disk_free or (lambda p: shutil.disk_usage(p).free)
        self.spawn = spawn or spawn_finalizer
        self.warmup = float(warmup)                           # seconds a start may wait for the encoder to open
        self._log = log
        self.settings = dict(DEFAULTS)
        self.rec = self.replay = None
        self.finishing = []
        self.bg = []
        self.muxes = []                                       # running ffmpeg muxes that are not a take's own stop-time
        self._closing = threading.Event()                     # mux (recovery, replay save): close() kills them
        self._notice = None
        self._sizes = {}
        self._disk_t = -1e9
        self._warned = False
        self._recent, self._recent_t = [], -1e9
        self._toggle_t = -1e9
        self._replay_n = 0
        self.readback_ms = 0.0
        self._mb = (None, 0.0, 0.0)
        self.auto_stop_at = None
        self.dir.mkdir(parents=True, exist_ok=True)
        try:                                                          # recordings never go into version control
            gi = self.dir / ".gitignore"
            if not gi.exists():
                gi.write_text("*\n", encoding="utf-8")
        except OSError:
            pass
        if persist:
            try:
                saved = json.loads((self.dir / ".settings.json").read_text(encoding="utf-8"))
                v = validate_cmd(dict(saved, cmd="rec", op="set"))
                self.settings.update({k: v[k] for k in DEFAULTS if k in v})
            except Exception:
                pass
        if self.encoders is None and self.ffmpeg and start_async:     # probe in the background, ready by first REC
            self._bg(lambda: probe_encoders(self.ffmpeg, self.popen, cache_dir=self.dir))
        if persist and self.settings["replay"]:                       # the replay buffer was left armed
            self._start_replay()

    # -- governor hooks
    @property
    def active(self):
        return self.rec is not None and not self.rec.stopping and not self.rec.failed

    @property
    def replay_active(self):
        return self.replay is not None and not self.replay.stopping and not self.replay.failed

    def cost(self):
        live = [s for s in (self.rec, self.replay) if s is not None and not s.stopping]
        encs = [getattr(s, "encoder", None) for s in live]
        return dict(active=bool(live), encoders=len(live), readback_ms=round(self.readback_ms, 3),
                    dropped=sum(s.writer.dropped for s in live if s.writer is not None),
                    fps=max((s.fps for s in live), default=0), res=self.settings["res"],
                    encoder=encs[0] if encs else None,
                    cpu_encode=any(e is not None and e != "h264_nvenc" for e in encs))

    # -- helpers
    def notice(self, msg, level="info"):
        self._notice = dict(msg=str(msg), level=level, t=time.time())
        self._log(f"[rec] {msg}")

    def _bg(self, fn, *a):
        th = threading.Thread(target=fn, args=a, daemon=True, name="rec-bg")
        th.start()
        self.bg.append(th)
        return th

    def busy(self):
        self.bg = [t for t in self.bg if t.is_alive()]
        self.finishing = [s for s in self.finishing if not s.done]
        starting = any(s is not None and not s.ready and not s.failed and not s.stopping for s in (self.rec, self.replay))
        return bool(self.bg or self.finishing or starting)

    def _save_settings(self):
        if self.persist:
            try:
                (self.dir / ".settings.json").write_text(json.dumps(self.settings), encoding="utf-8")
            except Exception:
                pass

    def _mux(self, video, pcm, out, logpath, pad=False, concat=False):
        return run_mux(self.ffmpeg, self.popen, video, pcm, out, logpath, pad=pad, concat=concat, log=self._log,
                       procs=self.muxes)

    def _index_add(self, name, secs, s):
        index_add(self.dir, name, secs, s)
        self._recent_t = -1e9

    def recent(self, n=8):
        """Any thread but the render thread (it reads the folder): cached for 2 s."""
        now = time.monotonic()
        if now - self._recent_t < 2.0:
            return self._recent
        out = list_recordings(self.dir, n)
        self._recent, self._recent_t = out, now
        return out

    # -- control
    def command(self, c):
        """Render thread. Raises ValueError for a malformed command (the engine puts it in the live packet)."""
        c = validate_cmd(c)
        op = c["op"]
        if op == "toggle":
            now = self.clock()
            if now - self._toggle_t < TOGGLE_DEBOUNCE:      # a CC / pad / key bounce must not start + stop + start
                return
            self._toggle_t = now
            self.stop() if self.active else self.start()
        elif op == "start":
            self.start(c.get("seconds"), credits=c.get("credits"))
        elif op == "stop":
            self.stop()
        elif op == "save_replay":
            self.save_replay()
        elif op == "open_folder":
            if _WIN:
                try:
                    os.startfile(str(self.dir))                # noqa: S606 (explorer on the laptop)
                except Exception as ex:
                    self._log(f"[rec] open folder: {ex}")
        elif op == "set":
            new = {k: v for k, v in c.items() if k in DEFAULTS}
            replay_changed = any(k in new and new[k] != self.settings[k] for k in DEFAULTS)
            self.settings.update(new)
            self._save_settings()
            if self.settings["replay"] and (replay_changed or self.replay is None):
                if self.replay is not None:
                    self._stop_session(self.replay)
                    self.replay = None
                self._start_replay()
            elif not self.settings["replay"] and self.replay is not None:
                self._stop_session(self.replay)
                self.replay = None

    def _free(self):
        try:
            return self.disk_free(self.dir)
        except Exception:
            return None

    def _disk_ok(self):
        free = self._free()
        return free is None or free >= STOP_FREE

    def ready(self):
        """"" when a take can start now, else why not (one is running; the drive is nearly full). For a caller that
        must know before it starts something else with the take (a themed recording starts a show)."""
        if self.active:
            return "a recording is already running: stop it first"
        if not self._disk_ok():
            return "less than 500 MB free on the recordings drive"
        return ""

    def start(self, seconds=None, credits=None):
        """`seconds`: the take stops by itself after this long. `credits`: text lines written beside the file as
        <name>.credits.txt (what is shown and its licences; stage.themeshow.credits), so they travel with the video."""
        if self.active:
            return
        if not self._disk_ok():
            self.notice("not recording: less than 500 MB free on the recordings drive", "error")
            return
        self._warned = False
        s = Session(self, self.settings, "file")
        self.rec = s
        self.auto_stop_at = None if not seconds else ("pending", float(seconds))
        if credits:
            self._bg(self._write_credits, s.name, list(credits)) if self.start_async else self._write_credits(s.name, list(credits))
        if self.start_async:
            self._bg(self._start_session, s)
        else:
            self._start_session(s)

    def _start_session(self, s):
        s.start()
        if s.failed:
            self.notice(f"recording failed to start: {s.error}", "error")
            self.auto_stop_at = None
        elif s.kind == "file":
            extra = f", audio {s.s['audio']}" if s.with_audio else ", no audio"
            if s.encoder != "h264_nvenc":                   # M4: say it loudly, the CPU path heats the laptop
                self.notice(f"recording {s.name} on the CPU ({s.encoder}): NVENC is not available. Expect more heat "
                            f"and dropped frames; DRAFT quality / 30 fps help", "warn")
            else:
                self.notice(f"recording {s.name} ({s.source}, {s.fps} fps, {s.s['res']}, {s.encoder}{extra})", "info")

    def _write_credits(self, name, lines, kind="credits"):
        try:
            (self.dir / (Path(name).stem + f".{kind}.txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception as ex:
            self._log(f"[rec] {kind}: {ex}")

    def private_note(self, name, lines):
        """Render thread: <name>.private.txt beside a take that shows something private (stage.scenes)."""
        self._bg(self._write_credits, name, list(lines), "private") if self.start_async else self._write_credits(name, list(lines), "private")

    def _start_replay(self):
        if not self._disk_ok():
            self.notice("replay buffer off: less than 500 MB free", "error")
            return
        s = Session(self, self.settings, "replay")
        self.replay = s
        if self.start_async:
            self._bg(s.start)
        else:
            s.start()

    def _stop_session(self, s, error=None):
        if s is None:
            return
        s.stop(error=error)
        self.finishing.append(s)

    def stop(self, error=None):
        if self.rec is None or self.rec.stopping:
            return
        self._stop_session(self.rec, error=error)
        self.auto_stop_at = None

    def save_replay(self):
        s = self.replay
        if s is None or not s.ready:
            self.notice("replay buffer is off", "warn")
            return
        self._bg(self._save_replay, s, int(self.settings["replay_s"]))

    def _save_replay(self, s, want):
        try:
            lines = (s.parts / "list.csv").read_text(encoding="utf-8").strip().splitlines()
            segs = []
            for ln in lines:
                parts = ln.split(",")
                if len(parts) >= 3:
                    segs.append((parts[0], float(parts[1]), float(parts[2])))
            if not segs:
                self.notice("replay buffer is still filling", "warn")
                return
            pick, total = [], 0.0
            for seg in reversed(segs):
                pick.insert(0, seg)
                total += seg[2] - seg[1]
                if total >= want:
                    break
            stamp = time.strftime("%Y%m%d_%H%M%S")
            work = self.dir / ".parts" / f"replay_{stamp}"
            work.mkdir(parents=True, exist_ok=True)
            listing = []
            for i, (fn, a, b) in enumerate(pick):
                dst = work / f"part{i:03d}.ts"
                shutil.copyfile(s.parts / fn, dst)
                listing.append(f"file '{dst.as_posix()}'")
            (work / "list.txt").write_text("\n".join(listing) + "\n", encoding="utf-8")
            pcm = None
            if s.with_audio and s.sync is not None:
                a0, a1 = int(round(pick[0][1] * SR)), int(round(pick[-1][2] * SR))
                data = s.sink.read(a0, a1)
                pcm = work / "audio.pcm"
                pcm.write_bytes(np.clip(data * 32767.0, -32768, 32767).astype("<i2").tobytes())
            out = self.dir / f"replay_{stamp}.mp4"
            ok = self._mux(work / "list.txt", pcm, out, work / "ffmpeg.log", pad=pcm is not None, concat=True)
            if ok:
                shutil.rmtree(work, ignore_errors=True)
                secs = pick[-1][2] - pick[0][1]
                self._index_add(out.name, secs, s.s)
                self.notice(f"saved replay {out.name} ({secs:.0f} s)", "info")
            else:
                self.notice(f"replay save failed (parts in {work})", "error")
        except Exception as ex:
            self.notice(f"replay save failed: {ex}", "error")

    # -- crash recovery: parts left by a hard kill / an exit -> finished MP4s
    def recover(self, wait=False):
        def work():
            rb = self.dir / ".replay"                         # replay rings left by a hard kill: just space
            if rb.is_dir():
                mine = self.replay.parts if self.replay is not None else None
                for d in rb.iterdir():
                    if d != mine:
                        shutil.rmtree(d, ignore_errors=True)
            base = self.dir / ".parts"
            if not base.is_dir():
                return
            todo, again = sorted(base.iterdir()), []
            for attempt in (0, 1):
                for d in todo:
                    live = {s.parts for s in [self.rec, self.replay] + self.finishing if s is not None and not s.done}
                    if self._closing.is_set():
                        return
                    if not d.is_dir() or d in live or d.name.startswith("replay_"):
                        continue
                    try:
                        status, msg, _ = finalize_parts(d, self.ffmpeg, self.popen, self.disk_free, self._log,
                                                        procs=self.muxes)
                        if self._closing.is_set() and status != "ok":
                            self._log(f"[rec] {d.name}: not finished before Stage closed; finished at the next start")
                            return                          # close() killed the mux: not a failure, the parts stay
                        if status == "ok":
                            self.notice(f"recovered an interrupted recording: {msg}", "warn")
                        elif status in ("failed", "nospace"):
                            self.notice(msg, "warn")
                        elif status == "busy":
                            again.append(d)
                    except Exception as ex:
                        self._log(f"[rec] could not recover {d.name}: {ex}")
                # "busy" may be a Stage that was killed a moment ago (its lock looks fresh for LOCK_STALE seconds):
                # look once more when it would have gone stale, instead of leaving the take until the next start
                if attempt or not again or self._closing.wait(LOCK_STALE * 1.2):
                    break
                todo, again = again, []
            self._recent_t = -1e9
        if wait:
            work()
        else:
            self._bg(work)

    # -- the render-thread hook
    def frame(self, readers, t=None):
        """Call once per rendered frame, right after the screen render (before anything else draws). readers:
        {"output": (draw, (w, h))}, draw(fbo, size) being the compositor's final pass; pass {} when nothing was drawn.
        A reader with a 0 x 0 size (minimised window) counts as absent: the writer keeps time with the last frame.
        The capture gets ((draw, (w, h)), recording size) and draws the final pass at the recording's own size."""
        if self.finishing or self.bg:                       # finished takes and threads are let go here (render thread,
            self.finishing = [s for s in self.finishing if not s.done]      # the one that adds them): nothing else in
            self.bg = [th for th in self.bg if th.is_alive()]               # Stage calls busy()
        readers = {k: r for k, r in readers.items()
                   if r is not None and int(r[1][0]) > 0 and int(r[1][1]) > 0}
        for src, r in readers.items():
            self._sizes[src] = tuple(r[1])
        live = [s for s in (self.rec, self.replay) if s is not None and s.ready and not s.stopping]
        cap = self.capture
        if not live and not (cap is not None and getattr(cap, "pending", None)):
            return
        t = self.clock() if t is None else t
        t_a = time.perf_counter()
        if cap is not None:
            for (tc, data, size, tag) in cap.collect():
                for s, slot in (tag or ()):
                    s.offer(slot, data, size)
        wants = {}
        for s in live:
            if readers.get(s.source) is None:
                continue
            slot = s.cfr.take(t)
            if slot is not None:
                wants.setdefault((s.source, s.size), []).append((s, slot))
        for (src, size), tag in wants.items():
            if cap is not None and not cap.grab((readers[src], size), t, tag):
                for s, _ in tag:                          # readback ring full: the writer repeats the last frame
                    s.cap_skips += 1
        self.readback_ms += ((time.perf_counter() - t_a) * 1000.0 - self.readback_ms) * 0.05
        # housekeeping
        for s in live:
            err = s.dead()
            if err:
                self.notice(f"encoder stopped ({err}); recording stopped and saved what was captured", "error")
                if s is self.rec:
                    self.stop(error=err)
                else:
                    self._stop_session(s, error=err)
                    self.replay = None
        if self.auto_stop_at and self.rec is not None and self.rec.ready:
            if self.auto_stop_at[0] == "pending":
                self.auto_stop_at = ("at", self.rec.t0 + self.auto_stop_at[1])
            if t >= self.auto_stop_at[1]:
                self.stop()
        if t - self._disk_t >= 1.0 and (self.active or self.replay_active):
            self._disk_t = t
            free = self._free()
            part = self.rec.part_bytes() if self.active else 0      # H3: the stop-time mux needs a full copy
            if free is not None and free < STOP_FREE + part:
                self.notice(f"disk almost full ({free / 2 ** 20:.0f} MB free, the MP4 needs "
                            f"{part / 2 ** 20:.0f} MB more): recording stopped", "error")
                self.stop(error="disk full")
                if self.replay is not None:
                    self._stop_session(self.replay)
                    self.replay = None
            elif free is not None and free < WARN_FREE + part and not self._warned:
                self._warned = True
                self.notice(f"low disk space: {free / 2 ** 30:.1f} GB free (recording stops at 0.5 GB + the "
                            f"size of the recording)", "warn")

    def timing(self):
        """For the session log (stage.obs): while a take is being written, {file, ago, fps, source}; `ago` is how many
        seconds ago the video's time 0 was (frame k of the file shows the output at time 0 + k / fps, so an event that
        happened `x` seconds after time 0 is at `x` seconds into the video). None before the encoder is open and after
        the take stops. Render thread; a few attribute reads."""
        s = self.rec
        if s is None or not s.ready or s.stopping or s.failed or s.t0 is None:
            return None
        return dict(file=s.name, ago=self.clock() - s.t0, fps=s.fps, source=s.source)

    def auto_pending(self):
        """Headless --record-seconds: True until the timed recording has stopped and been written."""
        return self.auto_stop_at is not None or self.busy()

    def state(self):
        """Small and cheap (the engine puts it in every live packet): no folder listing; the file size is looked at
        at most twice a second."""
        s = self.rec if self.active else None
        now = time.monotonic()
        if s is None:
            self._mb = (None, 0.0, 0.0)
        elif self._mb[0] is not s or now - self._mb[1] >= 0.5:
            self._mb = (s, now, round(s.mb(), 1))
        st = dict(active=s is not None, starting=bool(s is not None and not s.ready),
                  saving=bool(self.finishing and any(not x.done and x.kind == "file" for x in self.finishing)),
                  elapsed=round(s.elapsed(), 1) if s else 0.0, mb=self._mb[2],
                  file=s.name if s else None,
                  dropped=(s.writer.dropped if s.writer else 0) + s.cap_skips if s else 0,
                  encoder=getattr(s, "encoder", None) if s else None,
                  cpu_encode=bool(s and getattr(s, "encoder", None) not in (None, "h264_nvenc")),
                  settings=dict(self.settings), notice=self._notice,
                  replay=dict(on=self.replay_active, ready=bool(self.replay and self.replay.ready),
                              secs=round(min(self.replay.elapsed(), self.settings["replay_s"]), 1) if self.replay_active else 0))
        return st

    def close(self, crash=False, budget=4.0, mux_wait=MUX_WAIT):
        """Show exit / crash unwinding. Bounded (about `budget` s, plus `mux_wait` s when a stopped take is still being
        written): the encoder is closed so the fragmented MP4 on disk is complete, the audio file is closed, and no
        mux is started here. Clean exit: a stop-time mux that is already running gets `mux_wait` seconds to end (a
        short take, or a long one that is nearly done, is then simply finished); what is still not written is handed
        to a detached process that muxes the parts into the final MP4, and the console says so. Crash: nothing more;
        the next start's recover() finishes it. A recovery or replay mux is killed (no ffmpeg outlives Stage holding a
        temp file); its parts stay for the next start. Never blocks on a long mux (H2)."""
        self.auto_stop_at = None
        self._closing.set()
        for p in list(self.muxes):
            try:
                p.kill()
            except Exception:
                pass
        if not crash:
            end = time.monotonic() + max(0.0, mux_wait)
            while any(not s.done and s.kind == "file" and s.stopping and s.ready for s in self.finishing) \
                    and time.monotonic() < end:
                time.sleep(0.02)
        t_end = time.monotonic() + budget                 # the budget proper starts after that wait
        for th in list(self.bg):                          # a session that is still starting
            th.join(max(0.0, min(1.0, t_end - time.monotonic())))
        if self.capture is not None and getattr(self.capture, "pending", None) and not crash:
            try:                                          # frames still in the readback ring go in first
                for (tc, data, size, tag) in self.capture.collect(force=True):
                    for s, slot in (tag or ()):
                        s.offer(slot, data, size)
            except Exception:
                pass
        sessions = [s for s in [self.rec, self.replay] + list(self.finishing) if s is not None]
        seen, handed = set(), []
        for s in sessions:
            if id(s) in seen:
                continue
            seen.add(id(s))
            s.handoff = True
            if s.done or s.failed:
                continue
            with s._lock:
                was_stopping = s.stopping
                s.stopping = True
                if s.t_end is None:
                    s.t_end = self.clock()
            if not s.ready:
                continue
            for p in list(s.mux_procs):                   # a stop-time mux still running: kill it, retry detached
                try:
                    p.kill()
                except Exception:
                    pass
            left = max(0.5, t_end - time.monotonic())
            if not was_stopping:                          # still recording: close it here, bounded
                s.total = max(s.cfr.last + 1, int(round((s.t_end - s.t0) * s.fps)), 1)
                s.writer.finish(s.total)
                try:
                    s.seal(timeout=left, abort=crash or s.kind == "replay")
                except Exception as ex:
                    self._log(f"[rec] seal failed: {ex}")
            else:                                         # its finalize thread is running: hurry it, bounded
                if crash or not s.sealed:
                    s.writer.abort()
                for th in s.threads:
                    if th.name == "rec-finalize" and th is not threading.current_thread():
                        th.join(max(0.1, min(left, 2.0)))
                        if th.is_alive() and not s.sealed:
                            try:
                                s.proc.kill()
                            except Exception:
                                pass
            if s.kind == "replay":
                shutil.rmtree(s.parts, ignore_errors=True)
            elif s.parts.exists():
                handed.append(s)
            s.done = True
        self.rec = self.replay = None
        for s in handed:
            if crash:
                self._log(f"[rec] {s.name}: left in {s.parts}; finished at the next start")
            else:
                self._log(f"[rec] {s.name} is not written yet: a separate process is finishing it now and keeps running "
                          f"after Stage has closed. The file will be {self.dir / s.name} (a long take needs a minute "
                          f"or two; until then its parts are in {s.parts})")
                try:
                    self.spawn(s.parts)
                except Exception as ex:
                    self._log(f"[rec] could not start the finisher ({ex}); finished at the next start")
        if self.capture is not None:
            try:
                self.capture.release()
            except Exception:
                pass


# ----------------------------------------------------------------------------- Stage glue (stage/app.py)
def parse_opts(text):
    """'fps=60,audio=off' -> validated settings dict (ValueError on junk)."""
    c = {"cmd": "rec", "op": "set"}
    for part in (text or "").split(","):
        if part.strip():
            k, _, v = part.partition("=")
            c[k.strip()] = v.strip().lower() in ("1", "true", "on", "yes") if k.strip() == "replay" else v.strip()
    out = validate_cmd(c)
    return {k: out[k] for k in DEFAULTS if k in out}


def for_stage(ctx, source, state_dir, output_size, log=print):
    """The recorder as Stage uses it: fenced GPU capture of the final pass, the analyser's capture tapped (source
    may be None: silence), files in <state_dir>/recordings/, interrupted recordings finished in the background."""
    r = Recorder(Path(state_dir) / "recordings", capture=FencedCapture(ctx), engine_audio=source,
                 program_size=output_size, log=log)
    r.recover()
    return r


if __name__ == "__main__":                                  # detached finisher: python -m stage.recorder --finalize <parts>
    import argparse
    _ap = argparse.ArgumentParser(description="finish an interrupted / handed-off recording")
    _ap.add_argument("--finalize", required=True, metavar="PARTS_DIR")
    _a = _ap.parse_args()
    _st, _msg, _ = finalize_parts(_a.finalize, find_ffmpeg(), wait_lock=60.0)
    print(f"[rec] {_st}: {_msg}")
    sys.exit(0 if _st in ("ok", "empty") else 1)
