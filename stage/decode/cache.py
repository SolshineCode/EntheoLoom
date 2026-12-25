"""VRAM-resident clip cache: every loop lives in the GPU as a compressed 2D texture array, one layer per frame.

What it is: `ClipCache` asks a `LoopLoader` for clips, uploads the decoded DXT frames into a texture array a few
per render frame (`service()`, with a byte budget), tracks bytes per clip against a budget, evicts least recently used clips that are
not pinned, and hands the render thread a handle (`get`) whose layer is chosen in the shader by frame index with
`SAMPLE_GLSL`. A clip is drawable as soon as one frame is uploaded: `frames_ready` grows while it loads.

What it is not: it does no decoding itself (the loader does), no timing or playhead logic (the caller picks the
frame index and clamps it to `frames_ready - 1` until the clip is complete), and no compositing. A clip that fails to load is retried on its own (see `want`). Every GL call
happens inside `service()`, `release()` and `handle.bind()`, so call those from the render thread that owns the
moderngl context only. The compressed array calls go through PyOpenGL on the current context (moderngl has no
compressed array upload), and the touched GL state (active unit, array texture binding, pixel unpack buffer) is
saved and restored around them.
"""
import ctypes
import logging
import sys
import threading
import time

import numpy as np

import OpenGL

if "OpenGL.GL" not in sys.modules:  # PyOpenGL's per call glGetError is wasted work on a hot path
    OpenGL.ERROR_CHECKING = False
    OpenGL.ERROR_LOGGING = False
from OpenGL import GL as gl  # noqa: E402
from OpenGL.raw.GL.VERSION.GL_1_3 import glCompressedTexImage3D as _raw_teximage3d  # noqa: E402
from OpenGL.raw.GL.VERSION.GL_1_3 import glCompressedTexSubImage3D as _raw_subimage3d  # noqa: E402

from stage.decode.hap import BLOCK_BYTES, dxt_size  # noqa: E402

# Streaming (long clips, LONG_CLIPS_DESIGN.md). With `stream_mb` set, a clip whose whole texture array would take more
# than that streams instead: its texture array is a RING of `stream_mb` worth of frames (at least MIN_RING), the loader
# decodes forward (and round) from where the playhead is, `service()` uploads a frame only while it lies less than
# ring - 1 frames ahead of the frame last drawn (so a frame still to be shown is never overwritten), and the
# compositor asks the handle which ring layer holds the frame it wants (`layer_for`). A wanted frame that is neither
# in the ring nor about to arrive (a restart, a jump, a scrub) restarts the decode there (a seek); meanwhile the
# nearest frame in the ring is shown. Memory: the ring in VRAM plus the loader's per-job cap in RAM, never the clip.
MIN_RING = 8
SEEK_SLACK = 6              # a wanted frame this close after the newest one in the ring is about to arrive: no seek

GL_COMPRESSED_RGB_S3TC_DXT1_EXT = 0x83F0
GL_COMPRESSED_RGBA_S3TC_DXT5_EXT = 0x83F3
INTERNAL_FORMAT = {"hap": GL_COMPRESSED_RGB_S3TC_DXT1_EXT, "hap_alpha": GL_COMPRESSED_RGBA_S3TC_DXT5_EXT,
                   "hap_q": GL_COMPRESSED_RGBA_S3TC_DXT5_EXT}

# Integer passed as the `format` argument of stage_sample.
FORMAT_ID = {"hap": 0, "hap_alpha": 1, "hap_q": 2}

SAMPLE_GLSL = """
// stage_sample: one picture from a clip's texture array.
//   tex    the clip's array texture (sampler2DArray), bound with handle.bind(unit)
//   uv     (0,0) is the picture's TOP-LEFT as encoded, (1,1) the bottom-right
//   frame  frame index as a float; the fraction is dropped. Clamp it to frames_ready - 1 first.
//   format 0 = hap (opaque RGB), 1 = hap_alpha (straight, not premultiplied, RGBA), 2 = hap_q (alpha is 1)
// Returns display RGBA with no extra colour correction. Hap Q is converted here from scaled YCoCg.
vec4 stage_sample(sampler2DArray tex, vec2 uv, float frame, int format) {
    vec4 c = texture(tex, vec3(uv, floor(frame)));
    if (format == 2) {
        c -= vec4(0.50196078431373, 0.50196078431373, 0.0, 0.0);
        float scale = (c.z * (255.0 / 8.0)) + 1.0;
        float co = c.x / scale;
        float cg = c.y / scale;
        float y = c.w;
        return vec4(y + co - cg, y + cg, y - co - cg, 1.0);
    }
    return c;
}
"""

_GL_NO_ERROR = 0
log = logging.getLogger("stage.decode.cache")

RETRY_FIRST_S = 2.0         # cooldown before the first retry of a failed clip; doubles each time
RETRY_CAP_S = 30.0
LOG_EVERY_S = 60.0          # a clip that keeps failing is logged at most this often
DEFAULT_UPLOAD_BYTES = 2 * 2 ** 20


class ClipHandle:
    """What `ClipCache.get` returns. A live view: `frames_ready` keeps growing while the clip uploads."""

    def __init__(self, entry):
        self._e = entry

    @property
    def glo(self):
        return self._e.tid

    @property
    def frames_ready(self):
        e = self._e
        return e.frames if (e.ring and e.uploaded) else e.uploaded      # a stream: any frame may be asked for

    @property
    def streaming(self):
        return bool(self._e.ring)

    def layer_for(self, frame, peek=False):
        """The texture array layer to sample for clip frame `frame`: the frame itself for a whole clip; for a stream the
        ring layer that holds it (and the playhead is noted for the read-ahead). A stream frame that is not in the ring
        gives the nearest earlier one, or None with `peek` (a blend partner that is not there is simply left out)."""
        e = self._e
        if not e.ring:
            return int(frame)
        return e.cache._layer_for(e, int(frame), peek)

    frames = property(lambda self: self._e.frames)
    width = property(lambda self: self._e.width)
    height = property(lambda self: self._e.height)
    format = property(lambda self: self._e.format)
    format_id = property(lambda self: FORMAT_ID[self._e.format])
    complete = property(lambda self: self._e.uploaded >= self._e.frames or bool(self._e.ring and self._e.uploaded))

    def bind(self, unit=0):
        """Bind the array texture to texture unit `unit` (leaves that unit active, as moderngl's own use() does)."""
        gl.glActiveTexture(gl.GL_TEXTURE0 + unit)
        gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, self._e.tid)


class _Entry:
    def __init__(self, clip_id, path):
        self.clip_id, self.path = clip_id, path
        self.state = "loading"          # loading | ready | failed
        self.error = None
        self.tid = None
        self.width = self.height = self.frames = self.frame_bytes = self.nbytes = 0
        self.format = None
        self.uploaded = 0
        self.last_used = 0
        self.handle = ClipHandle(self)
        self.fails = 0                  # consecutive failures, drives the backoff
        self.retries = 0
        self.next_retry = None          # clock time of the next automatic retry while failed
        self.budget_fail = False        # failed only because everything else was pinned
        self.warning = None
        self.need = 0                   # bytes of VRAM the clip wants, known once its header is read
        self.last_log = float("-inf")
        self.ring = 0                   # a stream: layers in its ring texture (0: the whole clip is resident)
        self.cache = None
        self.slots = {}                 # stream: frame -> ring layer
        self.slot_frame = []            # stream: ring layer -> frame (-1 empty)
        self.next_slot = 0              # stream: the ring layer the next upload goes to
        self.next_idx = 0               # stream: the frame the decode delivers next
        self.newest = -1                # stream: the last frame uploaded
        self.want_frame = 0             # stream: the frame last drawn
        self.seek_to = None             # stream: restart the decode here on the next service()
        self.seeks = 0


class ClipStatus:
    """`error` is the last error (kept while a retry loads, cleared once the clip is ready). `retries` counts
    automatic retries so far, `next_retry` is the clock time (monotonic seconds) of the next one while failed and
    `retry_in` the seconds left. `warning` is non-fatal (for example a frame count that differs from the header)."""

    def __init__(self, state, error, frames_ready, frames, retries=0, next_retry=None, retry_in=None, warning=None):
        self.state, self.error, self.frames_ready, self.frames = state, error, frames_ready, frames
        self.retries, self.next_retry, self.retry_in, self.warning = retries, next_retry, retry_in, warning

    def __repr__(self):
        return f"ClipStatus({self.state!r}, {self.error!r}, {self.frames_ready}/{self.frames})"


class ClipCache:
    def __init__(self, ctx, loader, vram_budget_mb=1200, uploads_per_frame=None,
                 upload_bytes_per_service=DEFAULT_UPLOAD_BYTES, clock=time.monotonic, warm_up=True, stream_mb=None):
        """`upload_bytes_per_service` is the most `service()` uploads per call (it always uploads at least one
        frame, so it can overshoot by less than one frame). `uploads_per_frame`, if given, additionally caps the
        number of frames per call. `clock` returns seconds and exists so tests can drive the retry timers. With
        `warm_up` (default) the constructor makes and deletes a tiny compressed texture array: the driver's first
        compressed array allocation costs about 20 ms, which would otherwise land inside a render frame."""
        self.ctx, self.loader = ctx, loader
        self.budget_bytes = int(vram_budget_mb * 2 ** 20)
        # streaming (see MIN_RING): off unless asked for, so a whole clip behaves exactly as before
        self.stream_bytes = None if not stream_mb else max(1, int(min(float(stream_mb), vram_budget_mb) * 2 ** 20))
        self._streams = []              # stream entries that keep being serviced after their first frame
        self.uploads_per_frame = None if uploads_per_frame is None else max(1, int(uploads_per_frame))
        self.upload_bytes_per_service = max(1, int(upload_bytes_per_service))
        self._clock = clock
        self._retries = 0
        exts = getattr(ctx, "extensions", None)
        self._s3tc = exts is None or "GL_EXT_texture_compression_s3tc" in exts
        self._gl_thread = None          # the thread that first called service(): the only one allowed to use GL
        self._wrong_thread_logged = False
        self._evicted = False
        if warm_up:
            self._warm_up()
        self._entries = {}              # clip_id -> _Entry, in the order wanted
        self._work = []                 # entries that still need service (loading), in order
        self._pinned = frozenset()
        self._bytes = 0
        self._evictions = 0
        self._tick = 0
        self.last_service_ms = 0.0

    def _warm_up(self):
        """Pay the driver's one-off cost of the first compressed texture array now (construction time, on the GL
        thread) instead of inside the first `service()` that shows a clip."""
        saved = None
        tid = None
        try:
            saved = self._begin_gl()
            tid = int(gl.glGenTextures(1))
            gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, tid)
            gl.glTexStorage3D(gl.GL_TEXTURE_2D_ARRAY, 1, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 64, 64, 4)
            block = np.zeros(8 * 16 * 16, np.uint8)
            _raw_subimage3d(gl.GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 64, 64, 1, GL_COMPRESSED_RGB_S3TC_DXT1_EXT,
                            block.nbytes, ctypes.c_void_p(block.ctypes.data))
            self._drain_errors()                            # also waits for the driver to finish the work
        except Exception:  # noqa: BLE001  no usable context yet, or no S3TC: service() will report it properly
            log.debug("clip cache warm-up skipped", exc_info=True)
        finally:
            try:
                if tid is not None:
                    gl.glDeleteTextures(1, [tid])
                if saved is not None:
                    self._restore_state(saved)
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------------------------------ requests
    def want(self, clip_id, path):
        """Ask for a clip to be available. Idempotent. A failed clip is retried by a later `want` once its cooldown
        has passed (2 s, doubling to 30 s); a clip that failed only for lack of room is retried at once when room
        appears (see `pin`, `drop`), and `forget_failed` makes every failed clip retry on its next `want`."""
        e = self._entries.get(clip_id)
        if e is not None:
            if e.state == "failed":
                if path != e.path:
                    e.path, e.next_retry = path, self._clock()
                if e.next_retry is None or self._clock() >= e.next_retry:
                    self._retry(e)
            return
        e = self._entries[clip_id] = _Entry(clip_id, path)
        e.cache = self
        e.last_used = self._next_tick()
        self._work.append(e)
        self.loader.request(clip_id, path, max_total_bytes=self._limit())

    def pin(self, clip_ids):
        """Set the clips that must not be evicted (playing, cued or pending). Replaces the previous set. When the
        set shrinks, clips that failed for lack of room are retried at once."""
        new = frozenset(clip_ids)
        shrank = bool(self._pinned - new)
        changed = new != self._pinned
        self._pinned = new
        if changed and hasattr(self.loader, "set_priority"):
            self.loader.set_priority(new)
        if shrank:
            self._room_freed()

    def drop(self, clip_id):
        """Forget a clip (also clears a failure so `want` can try again) and free its VRAM."""
        e = self._entries.pop(clip_id, None)
        if e is not None:
            e.state = "dropped"             # a stale copy still in the work list must be skipped
            self._free(e)
            self.loader.cancel(clip_id)
            self._room_freed()

    def clear(self):
        """Forget every clip and free its VRAM. What is wanted or pinned afterwards loads again."""
        self.pin(())
        for k in list(self._entries):
            self.drop(k)

    def forget_failed(self):
        """Clear every failure (cooldown and backoff) so the next `want` of each failed clip retries at once.
        Call after a library rescan."""
        now = self._clock()
        for e in self._entries.values():
            if e.state == "failed":
                e.fails, e.next_retry = 0, now

    def get(self, clip_id):
        """A ClipHandle once at least one frame is uploaded, else None."""
        e = self._entries.get(clip_id)
        if e is None or e.state == "failed" or e.uploaded < 1:
            return None
        e.last_used = self._next_tick()
        return e.handle

    def status(self, clip_id):
        """ClipStatus (state loading | ready | failed, error text, frames_ready, frames) or None if unknown."""
        e = self._entries.get(clip_id)
        if e is None:
            return None
        retry_in = None if e.next_retry is None else max(0.0, e.next_retry - self._clock())
        return ClipStatus(e.state, e.error, e.uploaded, e.frames, e.retries,
                          e.next_retry if e.state == "failed" else None, retry_in if e.state == "failed" else None,
                          e.warning)

    def stats(self):
        """clips (with a texture), loading, failed, bytes (in VRAM), budget, ram_bytes (decoded, waiting for
        upload), evictions, retries (automatic retries so far)."""
        ram = getattr(self.loader, "pending_bytes", None)
        return {"clips": sum(1 for e in self._entries.values() if e.tid is not None), "bytes": self._bytes,
                "budget": self.budget_bytes, "loading": sum(1 for e in self._entries.values() if e.state == "loading"),
                "evictions": self._evictions, "failed": sum(1 for e in self._entries.values() if e.state == "failed"),
                "ram_bytes": int(ram()) if callable(ram) else 0, "retries": self._retries}

    # --------------------------------------------------------------------------------------------- service
    def service(self):
        """Render thread, once per frame: allocate at most one texture array and upload decoded frames up to
        `upload_bytes_per_service` bytes (at least one frame; also at most `uploads_per_frame` frames if that was
        set). A clip's first upload is a single frame so it can be drawn at once. Never waits for the loader and
        never raises: a clip whose load or upload throws is failed (and retried later), and the GL state it touched
        is restored. Only the thread that first called this may call it (anything else is ignored with a log line)."""
        me = threading.get_ident()
        if self._gl_thread is None:
            self._gl_thread = me
        elif me != self._gl_thread:
            if not self._wrong_thread_logged:
                self._wrong_thread_logged = True
                log.error("ClipCache.service() called from a thread that does not own the GL context; ignored")
            return
        if not self._work and not self._streams:
            return
        t0 = time.perf_counter()
        frames_left = self.uploads_per_frame if self.uploads_per_frame is not None else 1 << 30
        bytes_left = self.upload_bytes_per_service
        allocated = 0
        saved = None
        try:
            # pinned and recently wanted clips first, so what is on stage fills before background prefetch
            live = [x for x in self._streams if x.state == "ready" and x.tid is not None]
            for e in sorted(self._work + live, key=lambda x: (x.clip_id not in self._pinned, x not in live)):
                if e.state != "loading" and e not in live:
                    continue
                try:
                    if e in live:                   # a stream that plays: read ahead (pinned ones first)
                        if frames_left > 0 and bytes_left > 0:
                            if saved is None:
                                saved = self._begin_gl()
                            n = self._upload(e, frames_left, bytes_left)
                            frames_left -= n
                            bytes_left -= n * e.frame_bytes
                        continue
                    st = self.loader.poll(e.clip_id)
                    if st is None:
                        self._fail(e, "loader lost the clip")
                        continue
                    e.warning = getattr(st, "warning", None)
                    if st.state == "failed":
                        self._fail(e, st.error or "load failed")
                        continue
                    if e.tid is None:
                        if st.frames_total <= 0 or not st.format:
                            continue
                        if allocated >= 1:      # one allocation per call: the next clip waits for the next frame
                            continue
                        if not self._s3tc:
                            self._fail(e, "this OpenGL context has no S3TC (DXT) texture compression "
                                          "(GL_EXT_texture_compression_s3tc), so Hap clips cannot be shown")
                            continue
                        if not self._reserve(e, st):
                            continue
                        if saved is None:
                            saved = self._begin_gl()
                        if not self._allocate(e):
                            continue
                        allocated += 1
                        if self._evicted:
                            self._evicted = False
                            self._room_freed()
                    elif 0 < st.frames_total < e.frames:
                        e.frames = max(st.frames_total, e.uploaded)      # the file held fewer frames than declared
                    if frames_left > 0 and bytes_left > 0:
                        if saved is None:
                            saved = self._begin_gl()
                        n = self._upload(e, frames_left, bytes_left)
                        frames_left -= n
                        bytes_left -= n * e.frame_bytes
                except Exception as ex:  # noqa: BLE001  one clip must not take the render loop down
                    self._fail(e, f"{type(ex).__name__}: {ex}")
        finally:
            if saved is not None:
                try:
                    self._restore_state(saved)
                except Exception:  # noqa: BLE001
                    log.exception("could not restore GL state after a clip upload")
            self._work = [e for e in self._work if e.state == "loading"]
            self._streams = [e for e in self._streams if e.state == "ready" and e.tid is not None]
            self.last_service_ms = (time.perf_counter() - t0) * 1000

    def release(self):
        """Free every texture and forget every clip (loader requests are cancelled; the loader stays open)."""
        for cid, e in list(self._entries.items()):
            self._free(e)
            self.loader.cancel(cid)
        self._entries.clear()
        self._work = []
        self._streams = []
        self._bytes = 0

    # ------------------------------------------------------------------------------------------ internals
    def _next_tick(self):
        self._tick += 1
        return self._tick

    def _fail(self, e, msg, budget=False):
        """Mark the clip failed, free what it held and schedule its next automatic retry."""
        e.state, e.error, e.budget_fail = "failed", msg, budget
        try:
            self._free(e)
        except Exception:  # noqa: BLE001
            log.exception("could not free clip %s after a failure", e.clip_id)
        try:
            self.loader.cancel(e.clip_id)
        except Exception:  # noqa: BLE001
            pass
        e.fails += 1
        now = self._clock()
        wait = min(RETRY_FIRST_S * 2 ** (e.fails - 1), RETRY_CAP_S)
        e.next_retry = now + wait
        if now - e.last_log >= LOG_EVERY_S:
            e.last_log = now
            log.warning("clip %s failed: %s (retry %d in %.0f s)", e.clip_id, msg, e.retries + 1, wait)

    def _retry(self, e):
        """Start a failed clip over. The last error stays visible in status() until the clip is ready."""
        e.state, e.next_retry, e.budget_fail = "loading", None, False
        e.retries += 1
        self._retries += 1
        self._work.append(e)
        self.loader.request(e.clip_id, e.path, max_total_bytes=self._limit())

    def _limit(self):
        """What the loader may refuse a clip over: the budget, or nothing when big clips stream (the cache decides)."""
        return None if self.stream_bytes else self.budget_bytes

    def stream_stats(self, clip_id):
        """A stream's state for tests and the panel: ring, resident frames, newest, wanted frame, seeks; None if the
        clip is not a stream."""
        e = self._entries.get(clip_id)
        if e is None or not e.ring:
            return None
        return dict(ring=e.ring, resident=len(e.slots), newest=e.newest, want=e.want_frame, seeks=e.seeks,
                    bytes=e.nbytes, frames=e.frames)

    # ------------------------------------------------------------------------------------------ streams
    def _layer_for(self, e, frame, peek):
        n = max(e.frames, 1)
        frame %= n
        if not peek:
            e.want_frame = frame
        layer = e.slots.get(frame)
        if layer is not None:
            return layer
        if peek:
            return None
        if not e.slots:
            return 0
        ahead = (frame - e.newest) % n
        if not (0 < ahead <= SEEK_SLACK) and e.seek_to is None:
            e.seek_to = frame                                       # not there and not about to be: decode from here
        back = min(e.slots, key=lambda f: (frame - f) % n)          # meanwhile the nearest earlier frame in the ring
        return e.slots[back]

    def _stream_seek(self, e):
        e.seek_to, start = None, e.seek_to
        e.seeks += 1
        self.loader.cancel(e.clip_id)
        e.next_idx = start
        e.newest = (start - 1) % max(e.frames, 1)                   # what arrives next is `start`: no second seek for it
        self.loader.request(e.clip_id, e.path, max_total_bytes=None, start=start, wrap=True)

    def _stream_allowed(self, e):
        """How many frames may be uploaded now without overwriting one still to be shown."""
        n = max(e.frames, 1)
        ahead = (e.next_idx - e.want_frame) % n
        if n - ahead <= SEEK_SLACK + 1:                             # the decode is a little behind the playhead: catch up
            ahead = 0
        return max(0, e.ring - 1 - ahead)

    def _stream_upload(self, e, max_bytes):
        if e.seek_to is not None:
            self._stream_seek(e)
        st = self.loader.poll(e.clip_id)
        if st is None:
            self.loader.request(e.clip_id, e.path, max_total_bytes=None, start=e.next_idx, wrap=True)
            return 0
        if st.state == "failed":
            self._fail(e, st.error or "stream failed")
            return 0
        limit = 1 if e.uploaded == 0 else self._stream_allowed(e)
        if limit <= 0:
            return 0
        frames = self.loader.take(e.clip_id, limit, max_bytes=max_bytes)
        n = 0
        gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, e.tid)
        fmt = INTERNAL_FORMAT[e.format]
        for idx, data in frames:
            if len(data) != e.frame_bytes or not 0 <= idx < e.frames:
                raise ValueError(f"loader delivered an unexpected stream frame (index {idx}, {len(data)} bytes)")
            layer = e.next_slot
            old = e.slot_frame[layer]
            if old >= 0:
                e.slots.pop(old, None)
            arr = np.frombuffer(data, np.uint8)
            _raw_subimage3d(gl.GL_TEXTURE_2D_ARRAY, 0, 0, 0, layer, e.width, e.height, 1, fmt, len(data),
                            ctypes.c_void_p(arr.ctypes.data))
            e.slot_frame[layer], e.slots[idx] = idx, layer
            e.next_slot = (layer + 1) % e.ring
            e.newest, e.next_idx = idx, (idx + 1) % max(e.frames, 1)
            e.uploaded += 1
            n += 1
        err = gl.glGetError()
        if err != _GL_NO_ERROR:
            raise RuntimeError(f"GL error 0x{err:X} during stream upload")
        if n and e.state == "loading":
            e.state, e.error, e.next_retry, e.fails = "ready", None, None, 0
            if e not in self._streams:
                self._streams.append(e)
        return n

    def _room_freed(self):
        """Something was evicted, dropped or unpinned: clips that failed for lack of room get another go now."""
        pinned_bytes = sum(v.nbytes for v in self._entries.values() if v.tid is not None and v.clip_id in self._pinned)
        for e in list(self._entries.values()):
            if e.state == "failed" and e.budget_fail and e.need <= self.budget_bytes - pinned_bytes:
                self._retry(e)

    def _free(self, e):
        if e.tid is not None:
            gl.glDeleteTextures(1, [e.tid])
            self._bytes -= e.nbytes
            e.tid = None
        e.uploaded = 0
        e.nbytes = 0
        if e.ring:
            e.ring, e.slots, e.slot_frame, e.newest, e.seek_to = 0, {}, [], -1, None
            if e in self._streams:
                self._streams.remove(e)

    def _reserve(self, e, st):
        """Record the clip's size and make room for it, evicting LRU unpinned clips. False if it failed."""
        e.width, e.height, e.frames, e.format = st.width, st.height, st.frames_total, st.format
        e.frame_bytes = dxt_size(e.width, e.height, e.format)
        need = e.need = e.frame_bytes * e.frames
        mb = 1 / 2 ** 20
        if self.stream_bytes and need > self.stream_bytes and e.frames > MIN_RING:
            ring = min(e.frames, max(MIN_RING, self.stream_bytes // max(e.frame_bytes, 1)))
            e.ring = int(ring)
            e.slot_frame, e.slots, e.next_slot, e.newest = [-1] * e.ring, {}, 0, -1
            need = e.need = e.frame_bytes * e.ring
            # the loader's job became a stream: decode from frame 0, round and round
            self.loader.request(e.clip_id, e.path, max_total_bytes=None, start=0, wrap=True)
        if need > self.budget_bytes:
            self._fail(e, f"clip needs {need * mb:.1f} MB of VRAM, more than the whole budget "
                          f"of {self.budget_bytes * mb:.1f} MB")
            return False
        victims = [v for v in self._entries.values()
                   if v is not e and v.tid is not None and v.clip_id not in self._pinned]
        free_after = self.budget_bytes - self._bytes + sum(v.nbytes for v in victims)
        if need > free_after:           # evicting everything evictable would not be enough: evict nothing
            self._fail(e, f"clip needs {need * mb:.1f} MB but only {free_after * mb:.1f} MB of "
                          f"{self.budget_bytes * mb:.1f} MB can be freed and everything else is pinned", budget=True)
            return False
        while self._bytes + need > self.budget_bytes:
            v = min(victims, key=lambda x: x.last_used)
            victims.remove(v)
            self._entries.pop(v.clip_id)
            v.state = "evicted"
            self._free(v)
            self.loader.cancel(v.clip_id)
            self._evictions += 1
            self._evicted = True
        e.nbytes = need
        return True

    @staticmethod
    def _save_state():
        return (int(gl.glGetIntegerv(gl.GL_ACTIVE_TEXTURE)), int(gl.glGetIntegerv(gl.GL_TEXTURE_BINDING_2D_ARRAY)),
                int(gl.glGetIntegerv(gl.GL_PIXEL_UNPACK_BUFFER_BINDING)))

    def _begin_gl(self):
        """Save the state we touch, then make the context safe for our uploads: no pixel unpack buffer bound (a
        bound one turns our host pointers into buffer offsets) and no stale error left by someone else."""
        saved = self._save_state()
        gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, 0)
        self._drain_errors()
        return saved

    @staticmethod
    def _drain_errors():
        """Clear pending GL errors, at most 16 (a lost context reports one forever). Returns the first one."""
        first = _GL_NO_ERROR
        for _ in range(16):
            err = gl.glGetError()
            if err == _GL_NO_ERROR:
                break
            first = first or err
        return first

    @staticmethod
    def _restore_state(saved):
        active, array_binding, pbo = saved
        gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, array_binding)   # the unit that was active when we started
        gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, pbo)
        gl.glActiveTexture(active)

    def _allocate(self, e):
        """Create the texture array (storage for every layer). Needs the saved state already taken."""
        tid = None
        try:
            self._drain_errors()                      # drop errors left by someone else so ours is ours
            gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, 0)
            tid = int(gl.glGenTextures(1))
            gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, tid)
            fmt = INTERNAL_FORMAT[e.format]
            try:
                gl.glTexStorage3D(gl.GL_TEXTURE_2D_ARRAY, 1, fmt, e.width, e.height, e.ring or e.frames)
                err = gl.glGetError()
            except Exception:  # noqa: BLE001  no immutable storage on this context
                err = 1
            if err != _GL_NO_ERROR and err != 0x505:
                for _ in range(8):
                    if gl.glGetError() == _GL_NO_ERROR:
                        break
                _raw_teximage3d(gl.GL_TEXTURE_2D_ARRAY, 0, fmt, e.width, e.height, e.ring or e.frames, 0,
                                e.frame_bytes * (e.ring or e.frames), None)
                err = gl.glGetError()
            if err != _GL_NO_ERROR:
                gl.glDeleteTextures(1, [tid])
                tid = None
                self._fail(e, "could not allocate the texture array" +
                           (" (out of video memory)" if err == 0x505 else f" (GL error 0x{err:X})"))
                return False
            for p, v in ((gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR), (gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR),
                         (gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE), (gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE),
                         (gl.GL_TEXTURE_BASE_LEVEL, 0), (gl.GL_TEXTURE_MAX_LEVEL, 0)):
                gl.glTexParameteri(gl.GL_TEXTURE_2D_ARRAY, p, v)
        except Exception as ex:  # noqa: BLE001
            if tid is not None:                       # created before the failure, never reached e.tid
                try:
                    gl.glDeleteTextures(1, [tid])
                except Exception:  # noqa: BLE001
                    pass
            self._fail(e, f"GL allocation failed: {ex}")
            return False
        e.tid = tid
        self._bytes += e.nbytes
        return True

    def _upload(self, e, limit, max_bytes):
        """Upload pending frames of `e`: at most `limit` frames, stopping once `max_bytes` have been taken (the
        last frame may overshoot). Returns how many were uploaded."""
        if e.ring:
            try:
                return self._stream_upload(e, max_bytes)
            except Exception as ex:  # noqa: BLE001
                self._fail(e, f"stream upload failed: {ex}")
                return 0
        if e.uploaded == 0:
            limit = 1                                   # a clip's first upload is one frame: drawable at once
        frames = self.loader.take(e.clip_id, limit, max_bytes=max_bytes)
        if not frames:
            self._maybe_complete(e)
            return 0
        n = 0
        try:
            gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, e.tid)
            fmt = INTERNAL_FORMAT[e.format]
            for idx, data in frames:
                if idx != e.uploaded or idx >= e.frames or len(data) != e.frame_bytes:
                    raise ValueError(f"loader delivered an unexpected frame (index {idx}, {len(data)} bytes; "
                                     f"expected index {e.uploaded} of {e.frames}, {e.frame_bytes} bytes)")
                arr = np.frombuffer(data, np.uint8)
                _raw_subimage3d(gl.GL_TEXTURE_2D_ARRAY, 0, 0, 0, idx, e.width, e.height, 1, fmt, len(data),
                                ctypes.c_void_p(arr.ctypes.data))
                e.uploaded += 1
                n += 1
            err = gl.glGetError()
            if err != _GL_NO_ERROR:
                raise RuntimeError(f"GL error 0x{err:X} during upload")
        except Exception as ex:  # noqa: BLE001
            self._fail(e, f"upload failed: {ex}")
            return n
        self._maybe_complete(e)
        return n

    def _maybe_complete(self, e):
        if e.state == "loading" and e.tid is not None and e.uploaded >= e.frames:
            e.state, e.error, e.next_retry, e.fails = "ready", None, None, 0
            self.loader.cancel(e.clip_id)       # frees the loader's bookkeeping; the pixels are on the GPU now
