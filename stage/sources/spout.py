"""`SpoutSource`: a named Spout sender received into a GL texture on the render thread, once per frame.

What SpoutGL actually does (checked against the installed 0.1.x wheel, which wraps Spout 2.007): `receiveTexture(id,
target, invert, hostFBO)` finds the named sender in Spout's shared memory, opens the sender's shared DirectX 11
texture through the NV_DX_interop2 extension (`GLDX`) and copies it into OUR texture with one GPU framebuffer blit. So
it is a GPU to GPU copy on the same adapter: no pixels cross the CPU, but it is not literally zero copy, the receiver
always owns a texture of its own. `invert=False` keeps the shared texture's row order, which a standard Spout sender
(invert=True, as the root engine sends) makes top row first: exactly a clip's layer order. If Spout cannot open the
shared texture on this GPU (the sender runs on another adapter, for example the Intel iGPU of a hybrid laptop) it
falls back to a CPU memory share, which `getCPUshare()` / `isGLDXReady()` expose; this source reports that as a
warning and carries on. A call with texture id 0 only connects and tells the sender's size (`isUpdated()`).

Receiver interface (the subset of `SpoutGL.SpoutReceiver` this uses, so a fake can stand in): `setReceiverName`,
`getSenderList`, `receiveTexture`, `isUpdated`, `isConnected`, `getSenderWidth`, `getSenderHeight`, `getCPUshare`,
`isGLDXReady`, `releaseReceiver`.
"""
import logging
import time

from ..spout_out import is_own_sender
from .base import LiveSource
from .glutil import gl, restore_state, save_state

log = logging.getLogger("stage.sources.spout")

HOLD_LAST_S = 1.0        # a sender that stopped: keep showing its last frame this long, then skip the draw
SHOW_MISSING_S = 2.0     # a sender that never appeared: "starting" for this long, then a failed status (still waiting)
RETRY_RECEIVER_S = 2.0   # after SpoutGL itself failed (not installed, driver error)
MAX_SIDE = 16384


def default_receiver_factory():
    import SpoutGL
    return SpoutGL.SpoutReceiver()


class SpoutSource(LiveSource):
    kind = "spout"

    def __init__(self, sid, ctx, clock=time.monotonic, receiver_factory=None, force_copy=False):
        super().__init__(sid, ctx, clock, force_copy)
        self.sender_name = sid.name
        self._factory = receiver_factory or default_receiver_factory
        self._rcv = None
        self._next_receiver = 0.0
        self._started = clock()
        self._lost_since = None
        self.connected = False
        self.cpu_path = False             # frames come through system memory (other GPU, or no GL/DX interop)

    # ------------------------------------------------------------------------------------------------ render thread
    def service(self):
        t0 = time.perf_counter()
        try:
            self._service()
        except Exception as ex:  # noqa: BLE001  a bad driver call must not take the render loop down
            self._receiver_failed(f"{type(ex).__name__}: {ex}")
        finally:
            self.last_service_ms = (time.perf_counter() - t0) * 1000

    def _service(self):
        now = self._clock()
        if is_own_sender(self.sender_name):          # a show file can name it: never fed back into itself
            self._close_receiver()
            self.frames_ready, self.connected, self.cpu_path, self.warning = 0, False, False, None
            self.state, self.detail, self.next_retry = "failed", "Stage's own output", None
            self.error = "this is Stage's own Spout output: showing it here would feed the picture back into itself"
            return
        if self._rcv is None:
            if now < self._next_receiver:
                return
            try:
                self._rcv = self._factory()
                self._rcv.setReceiverName(self.sender_name)
            except Exception as ex:  # noqa: BLE001
                self._rcv = None
                self._receiver_failed(f"Spout is not available: {type(ex).__name__}: {ex}")
                return
        rcv = self._rcv
        if self.sender_name not in rcv.getSenderList():       # 0.1 ms; an absent name costs 2.6 ms in receiveTexture
            self._lost(now, "sender is not running")
            return
        saved = save_state()
        try:
            gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, 0)    # Spout's CPU-share path uploads with glTexSubImage2D:
            tex = self._tex                                  # a buffer left bound would turn its pointer into an offset
            ok = rcv.receiveTexture(tex.tex2d if tex is not None else 0, gl.GL_TEXTURE_2D, False, saved[3])
            if rcv.isUpdated():                                # connected, or the sender changed size
                w, h = int(rcv.getSenderWidth()), int(rcv.getSenderHeight())
                if not (0 < w <= MAX_SIDE and 0 < h <= MAX_SIDE):
                    self._lost(now, f"sender reports a size of {w} x {h}")
                    return
                tex = self._ensure_texture(w, h)
                ok = rcv.receiveTexture(tex.tex2d, gl.GL_TEXTURE_2D, False, saved[3])
            if not ok or not rcv.isConnected() or tex is None:
                self._lost(now, "sender stopped sending")
                return
            tex.publish()
            self.frames_ready = 1
            self.frames_received += 1
            self.last_frame_t = now
        finally:
            restore_state(saved)
        self.connected = True
        self._lost_since = None
        self.cpu_path = bool(rcv.getCPUshare()) or not bool(rcv.isGLDXReady())
        self.warning = ("frames come through system memory: the sender is probably on a different GPU than Stage "
                        "(or GL/DX interop is unavailable). Run both programs on the same GPU") if self.cpu_path else None
        self.state, self.error, self.next_retry = "ready", None, None
        self.detail = f"{self._tex.width} x {self._tex.height}" + (" (CPU path)" if self.cpu_path else "")

    def _lost(self, now, why):
        """The sender is not there (yet, or any more). Hold the last picture briefly, then stop drawing."""
        if self.connected or self.frames_ready:
            if self._lost_since is None:
                self._lost_since = now
                log.info("spout sender %r: %s", self.sender_name, why)
            self.connected = False
            if now - self._lost_since < HOLD_LAST_S:
                self.detail = f"{why}; holding the last frame"
                return
            self.frames_ready = 0
        self.connected = False
        self.cpu_path, self.warning = False, None
        if self._lost_since is None and now - self._started < SHOW_MISSING_S:
            self.state, self.detail = "loading", f"waiting for sender '{self.sender_name}'"
            return
        self.state = "failed"
        self.error = f"Spout sender '{self.sender_name}': {why}; waiting for it to come back"
        self.detail = "sender gone" if self._lost_since is not None else "no such sender"
        self.next_retry = None

    def _receiver_failed(self, msg):
        log.warning("spout source %s: %s", self.id, msg)
        self.frames_ready = 0
        self.connected = False
        self.state, self.error, self.detail = "failed", msg, "Spout error"
        self.retries += 1
        self._next_receiver = self._clock() + RETRY_RECEIVER_S
        self.next_retry = self._next_receiver
        self._close_receiver()

    def _close_receiver(self):
        rcv, self._rcv = self._rcv, None
        if rcv is not None:
            try:
                rcv.releaseReceiver()
            except Exception:  # noqa: BLE001
                pass

    def retry_now(self):
        self._next_receiver = 0.0

    def release(self):
        self._close_receiver()
        super().release()
