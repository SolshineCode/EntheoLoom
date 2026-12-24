"""`CameraSource` and `list_cameras()`: a webcam read on a worker THREAD, shown through the same handle as a clip.

The worker owns the `cv2.VideoCapture`: it opens it (which can take seconds or hang inside the driver), reads frames
at the requested size and rate, and reopens it with a backoff when it stops delivering. It never touches GL. Frames
move to the render thread through three preallocated buffers (write / ready / read): the worker fills the write
buffer, then swaps it with `ready` under a lock held for two assignments; the render thread swaps `ready` into `read`
and uploads from `read`, which the worker never touches. So the render thread never waits for the camera, and
`service()` uploads at most one frame per call (the newest, older ones are dropped). A hung `read()` hangs only the
worker; `release()` does not join it (daemon thread) and a late frame is discarded.

The worker converts each frame to RGBA (alpha 255) while it copies it into its write buffer, and the render thread
uploads that with `glTexSubImage2D(GL_RGBA)` into the RGBA8 texture, a straight copy. (Measured on the GTX 1650 Ti,
1280x720: RGBA 2.3 ms, 3-byte BGR 3.9 ms, BGRA 4.0 ms, so the conversion is done on the worker thread.)
OpenCV rows run top to bottom, which is a clip's layer order, so no flip is needed.

Room sensing: when a `stage.roomsense.RoomSense` is attached (`CameraSource.room`, set once by the app for every
camera, or the `room` argument), the worker hands it each captured frame after the hand-off to the render thread. The
sensing looks at about ten frames a second, keeps none, and only numbers leave it; it never raises into the worker.

Capture interface (a subset of cv2.VideoCapture, so a fake can stand in): `read() -> (ok, frame)`, `release()`. The
default opener is `cv2.VideoCapture(index, cv2.CAP_DSHOW)` with MJPG, width, height and fps set.
"""
import logging
import threading
import time

import numpy as np

from .base import LiveSource
from .glutil import gl, restore_state, save_state
from .registry import camera_index

log = logging.getLogger("stage.sources.camera")

DEFAULT_SIZE = (1280, 720)
DEFAULT_FPS = 30
BACKOFF_S = (0.5, 1.0, 2.0, 4.0, 8.0)       # then 8 s forever
STALL_S = 2.0                                # no frame this long from an open camera: reopen it
MAX_SIDE = 8192
MAX_PROBE = 6
OPEN_FAILS = 2                               # a camera that never opened is "failed" after this many tries


def cv2_opener(ident, size, fps):
    """Open a camera with OpenCV. `ident` is an int index or a device name (DirectShow's `video=<name>`)."""
    import cv2
    src = ident if isinstance(ident, int) else f"video={ident}"
    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"camera {ident!r} could not be opened (in use, unplugged or blocked in privacy settings)")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _bgr(fr):
    """A (h, w, 3) uint8 view or copy of whatever the camera delivered, or None."""
    a = np.asarray(fr)
    if a.dtype != np.uint8 or a.ndim not in (2, 3):
        return None
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    elif a.shape[2] == 4:
        a = a[:, :, :3]
    elif a.shape[2] != 3:
        return None
    return a


def _to_rgba(img, dst):
    """Copy a (h, w, 3) BGR frame into the (h, w, 4) RGBA buffer `dst` (alpha 255)."""
    try:
        import cv2
        cv2.cvtColor(img, cv2.COLOR_BGR2RGBA, dst=dst)
    except ImportError:
        dst[:, :, :3] = img[:, :, ::-1]
        dst[:, :, 3] = 255


class CameraSource(LiveSource):
    kind = "camera"
    room = None                                  # a stage.roomsense.RoomSense shared by every camera (set by the app)
    hands = None                                 # a stage.livehands.camera.Camera (set by the app): one camera is opened once, and Live hands looks at the same pictures

    def __init__(self, sid, ctx, clock=time.monotonic, size=DEFAULT_SIZE, fps=DEFAULT_FPS, opener=None,
                 backoff=BACKOFF_S, stall_s=STALL_S, force_copy=False, room=None):
        super().__init__(sid, ctx, clock, force_copy)
        if room is not None:
            self.room = room
        idx = camera_index(sid)
        self._ident = idx if idx is not None else sid.name
        self.req_size, self.fps = (int(size[0]), int(size[1])), max(1.0, float(fps))
        self._opener = opener or cv2_opener
        self._backoff, self._stall_s = tuple(backoff), float(stall_s)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._kick = threading.Event()            # retry_now / wake from a backoff wait
        self._bufs = None                          # [write, ready, read] numpy arrays, (h, w, 3) uint8
        self._ready_seq = self._read_seq = 0
        self._shape = None
        # worker -> render thread status (plain attribute writes, read without a lock; torn reads are harmless)
        self._w_state, self._w_error, self._w_next_retry = "loading", None, None
        self._w_retries = 0
        self.frames_captured = 0
        self.frames_dropped = 0                    # captured but replaced before the render thread took them
        self.uploads = 0
        self._thread = threading.Thread(target=self._run, name=f"stage-camera-{sid.name}", daemon=True)
        self._thread.start()

    # ---------------------------------------------------------------------------------------------- worker thread
    def _run(self):
        hands = self.hands
        try:
            self._loop(hands)
        finally:
            if hands is not None:
                hands.free(id(self))                 # after the camera is closed: Live hands may open it again

    def _loop(self, hands):
        cap, attempt, interval = None, 0, 1.0 / self.fps
        if hands is not None:
            hands.claim(id(self), self._ident)       # if Live hands has it open, it is given up now
        last_frame = next_due = 0.0
        while not self._stop.is_set():
            try:
                if cap is None:
                    self._w_state = "failed" if (self.frames_captured or self._w_retries >= OPEN_FAILS) else "loading"
                    cap = self._opener(self._ident, self.req_size, self.fps)
                    attempt = 0
                    last_frame = time.monotonic()
                    next_due = 0.0
                ok, fr = cap.read()
                now = time.monotonic()
                img = _bgr(fr) if ok and fr is not None else None
                if img is None:
                    if now - last_frame > self._stall_s:
                        raise RuntimeError(f"camera {self.sid.name} stopped delivering frames")
                    self._stop.wait(0.005)
                    continue
                last_frame = now
                self._put(img)
                self._w_state, self._w_error, self._w_next_retry = "ready", None, None
                lag = next_due - now                # pace: a source that returns instantly must not spin
                next_due = max(next_due, now) + interval
                if lag > 0:
                    self._stop.wait(lag)
            except Exception as ex:  # noqa: BLE001  open failure, read failure, driver error: all reconnect
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:  # noqa: BLE001
                        pass
                    cap = None
                wait = self._backoff[min(attempt, len(self._backoff) - 1)] if self._backoff else 0.0
                attempt += 1
                self._w_retries += 1
                # a camera that never opened counts as failed after OPEN_FAILS tries, so the fallback clip can stand in
                # (it keeps retrying in the background either way)
                self._w_state = "failed" if (self.frames_captured or self._w_retries >= OPEN_FAILS) else "loading"
                self._w_error = f"{type(ex).__name__}: {ex}"
                self._w_next_retry = self._clock() + wait
                log.info("camera %s: %s (retry in %.1f s)", self.sid.name, self._w_error, wait)
                self._kick.clear()
                self._kick.wait(wait) if not self._stop.is_set() else None
        if cap is not None:
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass

    def _put(self, img):
        h, w = img.shape[:2]
        if not (0 < w <= MAX_SIDE and 0 < h <= MAX_SIDE):
            raise RuntimeError(f"camera delivered a {w} x {h} picture")
        if self._shape != (h, w):                   # first frame, or the camera changed size: new buffers
            bufs = [np.full((h, w, 4), 255, np.uint8) for _ in range(3)]
            with self._lock:
                self._bufs, self._shape, self._ready_seq, self._read_seq = bufs, (h, w), 0, 0
        bufs = self._bufs
        _to_rgba(img, bufs[0])                      # outside the lock: only the worker touches slot 0
        with self._lock:
            if self._ready_seq != self._read_seq:
                self.frames_dropped += 1
            bufs[0], bufs[1] = bufs[1], bufs[0]
            self._ready_seq = self.frames_captured = self.frames_captured + 1
        room = self.room
        if room is not None:                        # after the hand-off: sensing never delays the picture
            room.submit(img, owner=id(self))
        if self.hands is not None:
            self.hands.offer(id(self), img)

    # ------------------------------------------------------------------------------------------------ render thread
    def service(self):
        t0 = time.perf_counter()
        try:
            self._service()
        except Exception as ex:  # noqa: BLE001
            self.frames_ready = 0
            self.state, self.error, self.detail = "failed", f"{type(ex).__name__}: {ex}", "upload failed"
            log.warning("camera %s upload failed: %s", self.sid.name, ex)
        finally:
            self.last_service_ms = (time.perf_counter() - t0) * 1000

    def take_frame(self):
        """The newest captured frame not yet taken, as a (h, w, 4) RGBA uint8 array the worker will not touch, or None.
        Render thread; holds the lock for two assignments only."""
        with self._lock:
            if self._ready_seq != self._read_seq and self._bufs is not None:
                b = self._bufs
                b[1], b[2] = b[2], b[1]
                self._read_seq = self._ready_seq
                return b[2]
        return None

    def _service(self):
        frame = self.take_frame()
        if frame is not None:
            h, w = frame.shape[:2]
            tex = self._ensure_texture(w, h)
            saved = save_state()
            align = 4
            try:
                gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, 0)
                align = int(gl.glGetIntegerv(gl.GL_UNPACK_ALIGNMENT))
                gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
                gl.glBindTexture(gl.GL_TEXTURE_2D, tex.tex2d)
                gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, w, h, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, frame)
                tex.publish()
            finally:
                gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, align)
                restore_state(saved)
            self.frames_ready = 1
            self.frames_received += 1
            self.uploads += 1
            self.last_frame_t = self._clock()
        s = self._w_state
        if self.frames_ready and self._w_state == "ready":
            self.state, self.error, self.next_retry = "ready", None, None
            self.detail = f"{self._tex.width} x {self._tex.height}"
        elif s == "failed" or (s == "loading" and self._w_error):
            # the camera went away (or has not opened yet): stop drawing a frozen picture
            if s == "failed":
                self.frames_ready = 0
            self.state = "failed" if s == "failed" else "loading"
            self.error, self.next_retry, self.retries = self._w_error, self._w_next_retry, self._w_retries
            self.detail = ("camera lost, reconnecting" if self.frames_captured else "camera not found, retrying")                 if s == "failed" else "opening the camera"
        elif not self.frames_ready:
            self.state, self.detail = "loading", "opening the camera"

    def retry_now(self):
        self._kick.set()

    def release(self):
        self._stop.set()
        self._kick.set()
        room = self.room
        if room is not None:
            try:
                room.forget(id(self))
            except Exception:  # noqa: BLE001
                pass
        super().release()


# ----------------------------------------------------------------------------------------------------- list_cameras
_probe_cache = {"t": 0.0, "value": None}


def list_cameras(max_index=MAX_PROBE - 1, timeout=3.0, opener=None, skip=(), cache_s=0.0):
    """Probe camera indexes 0..max_index and return `[{index, name, size, ok}]` for the ones that open.
    Each probe runs in its own thread so a driver that hangs costs at most `timeout` in total; a device is released
    the moment it was measured (no frame is read). `skip` lists indexes that are in use by a running CameraSource
    (opening them again would fail or steal them). Opening a camera briefly lights its LED. `cache_s` reuses a
    result that young (the panel polls)."""
    now = time.monotonic()
    skip = set(skip)
    if (cache_s and _probe_cache["value"] is not None and now - _probe_cache["t"] < cache_s
            and _probe_cache.get("skip", set()) <= skip):    # a camera skipped then (busy) and free now needs a new probe
        return [dict(c) for c in _probe_cache["value"] if c["index"] not in skip]
    out, lock = {}, threading.Lock()

    def probe(i):
        try:
            cap = (opener or _probe_open)(i)
        except Exception:  # noqa: BLE001
            cap = None
        try:
            if cap is None:
                return
            size = _probe_size(cap)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:  # noqa: BLE001
                    pass
        with lock:
            out[i] = size

    threads = []
    for i in range(0, min(int(max_index), 63) + 1):
        if i in skip:
            continue
        t = threading.Thread(target=probe, args=(i,), daemon=True, name=f"stage-camera-probe-{i}")
        t.start()
        threads.append(t)
    deadline = time.monotonic() + timeout
    for t in threads:
        t.join(max(0.0, deadline - time.monotonic()))
    with lock:
        found = dict(out)
    res = [dict(index=i, name=f"Camera {i}", size=list(found[i]), ok=True) for i in sorted(found)]
    _probe_cache.update(t=now, value=[dict(c) for c in res], skip=set(skip))
    return res


def _probe_open(i):
    import cv2
    try:                                           # OpenCV prints a warning per index that has no device
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:  # noqa: BLE001
        pass
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return None
    return cap


def _probe_size(cap):
    try:                                          # 3 and 4 are cv2.CAP_PROP_FRAME_WIDTH / HEIGHT (no cv2 import here)
        return int(cap.get(3)), int(cap.get(4))
    except Exception:  # noqa: BLE001
        return 0, 0
