"""`SourceCache`: the cache object the app hands the compositor in place of the bare `ClipCache`.

Ids that start with `live:` go to a live source (Spout sender or camera); everything else is delegated unchanged to
the real clip cache. A source is created by the first `want`, `get` or `pin` that names it, serviced on the render
thread in `service()`, and released once nothing has asked for it for `IDLE_RELEASE_S` (10 s). The compositor asks
every frame it draws a source, and the app pins what is on stage every frame, so a source in use never idles out.

For the compositor this looks like a clip cache: `get(id)` is None until the source has a frame (the draw is
skipped, like a clip that is still loading) and `status(id)` is a `SourceStatus` (state loading / ready / failed)
with the reason when a sender is gone or a camera lost. `SAMPLE_GLSL` is the clip cache's sampling code plus one
branch for format id 3 ("live": opaque RGB, alpha 1, no conversion), `FORMAT_ID` the clip cache's table plus
`"live": 3`.
"""
import logging
import threading
import time

from stage.decode.cache import FORMAT_ID as _CLIP_FORMAT_ID
from stage.decode.cache import SAMPLE_GLSL as _CLIP_SAMPLE_GLSL

from . import registry
from .base import LiveSource, SourceStatus
from .glutil import FORMAT_LIVE, FORMAT_LIVE_ID

log = logging.getLogger("stage.sources.cache")

IDLE_RELEASE_S = 10.0
MAX_SOURCES = 8                  # a runaway panel or assistant cannot open an unbounded number of devices
MAX_BAD = 64

FORMAT_ID = dict(_CLIP_FORMAT_ID, **{FORMAT_LIVE: FORMAT_LIVE_ID})
assert FORMAT_LIVE_ID not in _CLIP_FORMAT_ID.values()

# The clip cache's own sampling code is kept as stage_sample_clip and a new stage_sample in front of it handles
# format 3 ("live": layer 0, colour as is, alpha 1 because a Spout sender's alpha channel is often garbage and a
# camera has none) and passes every other format through, so this does not depend on the clip code's internals.
_SIG = "vec4 stage_sample(sampler2DArray tex, vec2 uv, float frame, int format)"
assert _SIG in _CLIP_SAMPLE_GLSL, "stage.decode.cache.SAMPLE_GLSL changed its stage_sample signature"
SAMPLE_GLSL = _CLIP_SAMPLE_GLSL.replace(_SIG, _SIG.replace("stage_sample", "stage_sample_clip"), 1) + """
%s {
    if (format == %d) return vec4(texture(tex, vec3(uv, 0.0)).rgb, 1.0);
    return stage_sample_clip(tex, uv, frame, format);
}
""" % (_SIG, FORMAT_LIVE_ID)


def default_source_factory(sid, ctx):
    if sid.kind == "spout":
        from .spout import SpoutSource
        return SpoutSource(sid, ctx)
    from .camera import CameraSource
    return CameraSource(sid, ctx)


class SourceCache:
    SAMPLE_GLSL = SAMPLE_GLSL
    FORMAT_ID = FORMAT_ID

    def __init__(self, clip_cache, ctx, source_factory=None, clock=time.monotonic, idle_release_s=IDLE_RELEASE_S,
                 lean=None):
        self.clips, self.ctx = clip_cache, ctx
        self._factory = source_factory or default_source_factory
        self._clock, self.idle_release_s = clock, float(idle_release_s)
        self._lean = lean
        self._sources = {}              # id -> LiveSource, in the order first wanted
        self._bad = {}                  # invalid live id -> reason (what status() reports)
        self._full = {}                 # live id refused only for want of room -> reason (asked again each time)
        self._lock = threading.Lock()   # sources / bad: app and HTTP threads read status and info
        self._gl_thread = None
        self.last_service_ms = 0.0

    def __getattr__(self, name):        # budget_bytes, loader, drop, uploads_per_frame ... of the real cache
        if name in ("clips", "_sources"):
            raise AttributeError(name)
        return getattr(self.clips, name)

    # ------------------------------------------------------------------------------------------------ requests
    def _touch(self, clip_id):
        """The source for a live id, created if needed; None when the id is invalid or there is no room."""
        with self._lock:
            src = self._sources.get(clip_id)
            if src is not None:
                src.last_wanted = self._clock()
                return src
            if clip_id in self._bad:
                return None
            try:
                sid = registry.parse(clip_id)
            except registry.SourceIdError as ex:
                if len(self._bad) < MAX_BAD:
                    self._bad[clip_id] = str(ex)
                return None
            if self._lean is not None:
                entry = self._lean.classify_source({"id": clip_id, "kind": sid.kind})
                if entry.cost != "live-ok":
                    if len(self._bad) < MAX_BAD:
                        self._bad[clip_id] = entry.reason or "live source disabled in Lean Mode"
                    return None
            if len(self._sources) >= MAX_SOURCES:
                if len(self._full) < MAX_BAD:   # not remembered as bad: it opens once another source has closed
                    self._full[clip_id] = f"at most {MAX_SOURCES} live sources are open at once"
                return None
            self._full.pop(clip_id, None)
            try:
                src = self._factory(sid, self.ctx)
            except Exception as ex:  # noqa: BLE001
                if len(self._bad) < MAX_BAD:
                    self._bad[clip_id] = f"{type(ex).__name__}: {ex}"
                return None
            src.last_wanted = self._clock()
            self._sources[clip_id] = src
            return src

    def want(self, clip_id, path=None):
        if registry.is_live_id(clip_id):
            self._touch(clip_id)
        else:
            self.clips.want(clip_id, path)

    def pin(self, clip_ids):
        ids = list(clip_ids)
        live = [i for i in ids if registry.is_live_id(i)]
        for i in live:                              # pinned = on stage = wanted
            self._touch(i)
        self.clips.pin([i for i in ids if not registry.is_live_id(i)])

    def get(self, clip_id):
        if not registry.is_live_id(clip_id):
            return self.clips.get(clip_id)
        src = self._touch(clip_id)
        if src is None or src.frames_ready < 1:
            return None
        return src.handle

    def status(self, clip_id):
        if not registry.is_live_id(clip_id):
            return self.clips.status(clip_id)
        with self._lock:
            src, bad = self._sources.get(clip_id), self._bad.get(clip_id) or self._full.get(clip_id)
        if src is not None:
            return src.status()
        if bad is not None:
            return SourceStatus("failed", bad, detail="not a valid live source")
        return None

    def clear(self):
        self.clips.clear()

    def forget_failed(self):
        self.clips.forget_failed()
        with self._lock:
            self._bad.clear()
            self._full.clear()
            srcs = list(self._sources.values())
        for s in srcs:
            s.retry_now()

    def drop(self, clip_id):
        if not registry.is_live_id(clip_id):
            return self.clips.drop(clip_id)
        with self._lock:
            src = self._sources.pop(clip_id, None)
            self._bad.pop(clip_id, None)
        if src is not None:
            self._release_source(src)

    # --------------------------------------------------------------------------------------------- render thread
    def service(self):
        """Once per render frame: the clip cache's service, then each live source's (one Spout receive or one camera
        upload each), then release the sources nobody wanted for `idle_release_s`."""
        me = threading.get_ident()
        if self._gl_thread is None:
            self._gl_thread = me
        elif me != self._gl_thread:
            self.clips.service()                    # it has its own thread guard and log line
            return
        t0 = time.perf_counter()
        self.clips.service()
        now = self._clock()
        with self._lock:
            srcs = list(self._sources.values())
        for src in srcs:
            if now - src.last_wanted > self.idle_release_s:
                with self._lock:
                    self._sources.pop(src.id, None)
                self._release_source(src)
                continue
            try:
                src.service()
            except Exception:  # noqa: BLE001  a source must not take the render loop down
                log.exception("live source %s: service failed", src.id)
        self.last_service_ms = (time.perf_counter() - t0) * 1000

    @staticmethod
    def _release_source(src):
        try:
            src.release()
        except Exception:  # noqa: BLE001
            log.exception("live source %s: release failed", src.id)

    def release(self):
        with self._lock:
            srcs, self._sources = list(self._sources.values()), {}
            self._bad.clear()
        for s in srcs:
            self._release_source(s)
        self.clips.release()

    # ------------------------------------------------------------------------------------------------ reporting
    def stats(self):
        """The clip cache's stats plus `live` (open sources), `live_bytes` (their VRAM, outside the clip budget)
        and `live_sources` (one `info()` dict per source)."""
        st = dict(self.clips.stats())
        with self._lock:
            srcs = list(self._sources.values())
        st["live"] = len(srcs)
        st["live_bytes"] = sum(s.nbytes for s in srcs)
        st["live_sources"] = [s.info() for s in srcs]
        return st

    def sources(self):
        """Open live sources: `{id: LiveSource}` (a snapshot)."""
        with self._lock:
            return dict(self._sources)
