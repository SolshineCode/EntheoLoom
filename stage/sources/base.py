"""What every live source shares: id, handle, status and the lifetime bookkeeping `SourceCache` uses."""
import time

from .glutil import LiveHandle, LiveTexture


class SourceStatus:
    """Same attributes as `stage.decode.cache.ClipStatus` (the compositor and app read `state`) plus `detail`.
    state: loading (no frame yet) | ready | failed (the source is gone or broken and keeps retrying by itself).
    `error` is the reason while failed (kept while it retries), `warning` is non-fatal (for example the sender is on
    another GPU so frames take a slower path), `detail` is a short human line for the panel in every state."""

    def __init__(self, state, error=None, frames_ready=0, frames=1, retries=0, next_retry=None, retry_in=None,
                 warning=None, detail=""):
        self.state, self.error, self.frames_ready, self.frames = state, error, frames_ready, frames
        self.retries, self.next_retry, self.retry_in, self.warning = retries, next_retry, retry_in, warning
        self.detail = detail

    def as_dict(self):
        return dict(state=self.state, error=self.error, warning=self.warning, detail=self.detail,
                    frames_ready=self.frames_ready, retries=self.retries, retry_in=self.retry_in)

    def __repr__(self):
        return f"SourceStatus({self.state!r}, {self.error!r}, {self.detail!r})"


class LiveSource:
    kind = "?"

    def __init__(self, sid, ctx, clock=time.monotonic, force_copy=False):
        self.sid, self.id, self.ctx, self._clock = sid, sid.id, ctx, clock
        self._force_copy = force_copy
        self.last_wanted = clock()
        self.handle = LiveHandle(self)
        self._tex = None
        self.frames_ready = 0
        self.state, self.error, self.warning, self.detail = "loading", None, None, "starting"
        self.retries, self.next_retry = 0, None
        self.frames_received = 0
        self.last_service_ms = 0.0
        self.last_frame_t = None

    # the handle reads these
    width = property(lambda self: self._tex.width if self._tex is not None else 0)
    height = property(lambda self: self._tex.height if self._tex is not None else 0)
    texture_id = property(lambda self: self._tex.array if self._tex is not None else None)

    @property
    def nbytes(self):
        return self._tex.nbytes if self._tex is not None else 0

    def _ensure_texture(self, w, h):
        """A texture of exactly w x h (replacing one of another size, which drops frames_ready to 0)."""
        if self._tex is not None and (self._tex.width, self._tex.height) == (w, h):
            return self._tex
        self.frames_ready = 0
        if self._tex is not None:
            self._tex.release()
            self._tex = None
        self._tex = LiveTexture(self.ctx, w, h, force_copy=self._force_copy)
        return self._tex

    def service(self):                       # render thread, once per frame
        raise NotImplementedError

    def retry_now(self):
        """`forget_failed`: try again at once instead of waiting out a backoff."""

    def status(self):
        retry_in = None if self.next_retry is None else max(0.0, self.next_retry - self._clock())
        return SourceStatus(self.state, self.error, self.frames_ready, 1, self.retries,
                            self.next_retry if self.state == "failed" else None,
                            retry_in if self.state == "failed" else None, self.warning, self.detail)

    def info(self):
        return dict(id=self.id, kind=self.kind, size=[self.width, self.height], mode=getattr(self._tex, "mode", None),
                    frames_received=self.frames_received, service_ms=round(self.last_service_ms, 3),
                    **self.status().as_dict())

    def release(self):
        self.frames_ready = 0
        if self._tex is not None:
            try:
                self._tex.release()
            finally:
                self._tex = None
