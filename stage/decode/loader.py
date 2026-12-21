"""Background decoding of Hap loops into raw DXT frames held in RAM. Threads only, no OpenGL.

What it is: `LoopLoader` runs `open_hap` plus frame parsing on a small pool of worker threads. The caller asks for a
clip with `request`, watches it with `poll`, and the cache pulls decoded frames with `take`, which removes them from
RAM. A bad file never raises on the caller's thread: it ends in a `failed` status with a message.

Backpressure: decoded frames nobody has taken yet are capped per job (`max_pending_bytes`, default 64 MB) and across
all jobs (`max_total_pending_bytes`, default 192 MB). A job that reaches a cap is parked: it gives its worker back,
so a worker is never stuck behind a clip nobody is draining. Every job may always hold one frame. Jobs run in
priority order: clips named in `set_priority` (the cache passes the pinned, on stage set) first, then first come
first served, and a priority clip may exceed the global cap by its first frame so it can always start.

Frame counts: the reader's frame count is what the file declares. If the file holds fewer frames the job completes
at the true count with a warning (status `frames_total` becomes the true count); if it holds none it fails.

Streams (long clips, LONG_CLIPS_DESIGN.md): `request(..., start=k, wrap=True)` decodes from frame k and, at the
end, on from frame 0 again, for ever, delivering absolute frame indexes. Such a job never becomes "ready": the cache
takes frames as its read-ahead window allows and the per-job cap parks it meanwhile, so it holds at most
`max_pending_bytes` of decoded frames however long the clip is. A seek is a cancel and a new request.

What it is not: it never touches the GPU and (outside a stream) never reads a frame twice.
"""
import inspect
import itertools
import threading
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional

from stage.decode.hap import open_hap


@dataclass(frozen=True)
class LoadStatus:
    state: str                      # "loading" | "ready" | "failed"
    error: Optional[str] = None
    frames_decoded: int = 0
    frames_total: int = 0
    width: int = 0
    height: int = 0
    fps: Optional[Fraction] = None
    format: Optional[str] = None
    pending_bytes: int = 0          # decoded but not yet taken
    warning: Optional[str] = None   # e.g. the file declared a different frame count than it holds


DEFAULT_MAX_PENDING_BYTES = 64 * 2 ** 20
DEFAULT_MAX_TOTAL_PENDING_BYTES = 192 * 2 ** 20


class _Job:
    def __init__(self, clip_id, path, max_total_bytes=None, seq=0, start=0, wrap=False):
        self.clip_id, self.path, self.max_total_bytes, self.seq = clip_id, path, max_total_bytes, seq
        self.start, self.wrap = max(0, int(start)), bool(wrap)   # a stream: from `start`, round and round
        self.next_idx = self.start                             # a stream's next absolute frame index
        self.cancel = threading.Event()
        self.state, self.error = "loading", None
        self.decoded = self.total = self.width = self.height = 0
        self.fps = self.format = None
        self.pending = []           # decoded frames not yet taken: [(index, bytes)]
        self.pending_bytes = 0
        self.warning = None
        self.reader = self.it = None
        self.held = None            # a decoded frame waiting for room
        self.parked = False         # waiting for the consumer, holds no worker
        self.running = False


class LoopLoader:
    def __init__(self, max_workers=2, opener=open_hap, max_pending_bytes=DEFAULT_MAX_PENDING_BYTES,
                 max_total_pending_bytes=DEFAULT_MAX_TOTAL_PENDING_BYTES):
        self._opener = opener
        self._max_pending = max(1, int(max_pending_bytes))
        self._max_total = max(1, int(max_total_pending_bytes))
        try:
            params = inspect.signature(opener).parameters
            self._opener_takes_limit = "max_total_bytes" in params or any(
                p.kind is p.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            self._opener_takes_limit = False
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)      # room appeared, a job arrived, cancel or close
        self._jobs = {}
        self._queue = []                                # jobs that are waiting for a worker (new or parked)
        self._priority = frozenset()
        self._seq = itertools.count()
        self._closed = False
        self._threads = [threading.Thread(target=self._worker, name=f"stage-loader-{i}", daemon=True)
                         for i in range(max(1, int(max_workers)))]
        for t in self._threads:
            t.start()

    # ------------------------------------------------------------------------------------------ public
    def request(self, clip_id, path, max_total_bytes=None, start=0, wrap=False):
        """Start decoding `path` as `clip_id` and return at once. Requesting a clip that is loading or ready from
        the same path does nothing; a failed clip or a different path starts over. `max_total_bytes` is passed to
        the opener (when it accepts it) to refuse clips whose decoded size is over that limit. `start` and `wrap`
        make it a stream (see the module doc); a stream request with a different start starts over (a seek)."""
        with self._lock:
            if self._closed:
                return
            old = self._jobs.get(clip_id)
            if old is not None:
                if old.path == path and old.state != "failed" and (not wrap or (old.wrap and old.start == start)):
                    return
                self._drop(old)
            job = self._jobs[clip_id] = _Job(clip_id, path, max_total_bytes, next(self._seq), start, wrap)
            self._queue.append(job)
            self._cv.notify_all()

    def set_priority(self, clip_ids):
        """Clips to decode first (and allowed to start when the global RAM cap is full). Replaces the old set."""
        with self._lock:
            self._priority = frozenset(clip_ids)
            self._cv.notify_all()

    def poll(self, clip_id):
        """A LoadStatus snapshot, or None if the clip is unknown (never requested, cancelled)."""
        with self._lock:
            j = self._jobs.get(clip_id)
            if j is None:
                return None
            return LoadStatus(j.state, j.error, j.decoded, j.total, j.width, j.height, j.fps, j.format,
                              j.pending_bytes, j.warning)

    def take(self, clip_id, max_frames, max_bytes=None):
        """Remove and return up to `max_frames` decoded frames as [(frame_index, dxt_bytes)], in order. With
        `max_bytes`, stop once the frames taken add up to that many bytes (so the last frame may overshoot it)."""
        with self._lock:
            j = self._jobs.get(clip_id)
            if j is None or not j.pending:
                return []
            n = taken = 0
            for _, data in j.pending:
                if n >= max_frames or (max_bytes is not None and taken >= max_bytes):
                    break
                taken += len(data)
                n += 1
            out, j.pending = j.pending[:n], j.pending[n:]
            j.pending_bytes -= taken
            if out:
                self._cv.notify_all()
            return out

    def pending_bytes(self):
        """Decoded bytes waiting for pickup across all clips."""
        with self._lock:
            return sum(j.pending_bytes for j in self._jobs.values())

    def cancel(self, clip_id):
        """Stop decoding and forget the clip, freeing its frames. Unknown ids are ignored."""
        with self._lock:
            j = self._jobs.pop(clip_id, None)
            if j is not None:
                self._drop(j)

    def close(self):
        with self._lock:
            self._closed = True
            for j in self._jobs.values():
                self._drop(j)
            self._jobs.clear()
            self._cv.notify_all()
        for t in self._threads:
            if t is not threading.current_thread():
                t.join()
        for j in list(self._queue):                     # readers of jobs that were parked or never started
            self._release_reader(j)
        self._queue.clear()

    # ------------------------------------------------------------------------------------------ internals
    def _drop(self, job):                       # call with the lock held
        job.cancel.set()
        job.pending = []
        job.pending_bytes = 0
        job.held = None
        self._cv.notify_all()

    @staticmethod
    def _release_reader(job):
        it, reader, job.it, job.reader = job.it, job.reader, None, None
        for obj in (it, reader):
            if obj is not None:
                try:
                    (obj.close)()
                except Exception:  # noqa: BLE001
                    pass

    def _total_pending(self):
        return sum(j.pending_bytes for j in self._jobs.values())

    def _has_room(self, job, size):             # call with the lock held
        if not job.pending:
            if job.clip_id in self._priority:
                return True                     # a live clip always gets its first frame in
            return self._total_pending() == 0 or self._total_pending() + size <= self._max_total
        if job.pending_bytes + size > self._max_pending:
            return False
        return self._total_pending() + size <= self._max_total

    def _runnable(self, job):                   # call with the lock held
        if job.cancel.is_set() or not job.parked:
            return True
        return job.held is None or self._has_room(job, len(job.held))

    def _pick(self):                            # call with the lock held; None when closing
        while True:
            if self._closed and not self._queue:
                return None
            ready = [j for j in self._queue if self._runnable(j)]
            if ready:
                job = min(ready, key=lambda j: (j.clip_id not in self._priority, j.seq))
                self._queue.remove(job)
                job.running, job.parked = True, False
                return job
            if self._closed:
                return None
            self._cv.wait()

    def _worker(self):
        while True:
            with self._lock:
                if self._closed:
                    return
                job = self._pick()
            if job is None:
                return
            try:
                self._step(job)
            except BaseException as e:  # noqa: BLE001  nothing may escape a worker
                self._finish(job, e)

    def _step(self, job):
        """Run `job` until it finishes, fails, is cancelled or has to wait for the consumer (then it parks)."""
        if job.cancel.is_set():
            self._finish(job, None, cancelled=True)
            return
        if job.reader is None:
            if job.max_total_bytes is not None and self._opener_takes_limit:
                reader = self._opener(job.path, max_total_bytes=job.max_total_bytes)
            else:
                reader = self._opener(job.path)
            job.reader = reader
            with self._lock:
                job.width, job.height, job.fps = reader.width, reader.height, reader.fps
                job.format, job.total = reader.texture_format, reader.frames
                job.warning = getattr(reader, "warning", None)
            job.it = self._frames(reader, job.start) if job.wrap else reader.iter_frames()
        while True:
            if job.cancel.is_set():
                self._finish(job, None, cancelled=True)
                return
            if job.held is None:
                try:
                    job.held = next(job.it)
                except StopIteration:
                    self._finish(job, None)
                    return
            with self._lock:
                if job.cancel.is_set():
                    pass
                elif job.wrap:                  # a stream: absolute indexes, round and round
                    if self._has_room(job, len(job.held)):
                        job.pending.append((job.next_idx, job.held))
                        job.pending_bytes += len(job.held)
                        job.decoded += 1
                        job.next_idx = (job.next_idx + 1) % max(job.total, 1)
                        job.held = None
                        continue
                    job.parked, job.running = True, False
                    self._queue.append(job)
                    self._cv.notify_all()
                    return
                elif job.decoded >= job.total:  # a reader must not deliver more than it declared
                    job.held = None
                    continue
                elif self._has_room(job, len(job.held)):
                    job.pending.append((job.decoded, job.held))
                    job.pending_bytes += len(job.held)
                    job.decoded += 1
                    job.held = None
                    continue
                else:
                    job.parked, job.running = True, False
                    self._queue.append(job)
                    self._cv.notify_all()
                    return
            # cancelled while deciding: loop back to the top and clean up

    @staticmethod
    def _frames(reader, start):
        """A stream's frames: from `start` to the end, then from 0 again, for ever (stops if a pass yields nothing)."""
        first = True
        while True:
            n = 0
            if first and start:
                try:
                    it = reader.iter_frames(start=start)
                except TypeError:                       # a reader without start: skip frames the slow way
                    it = (f for i, f in enumerate(reader.iter_frames()) if i >= start)
            else:
                it = reader.iter_frames()
            first = False
            for f in it:
                n += 1
                yield f
            if n == 0 and not start:
                return
            start = 0

    def _finish(self, job, exc, cancelled=False):
        reader_warning = getattr(job.reader, "warning", None)
        self._release_reader(job)
        with self._lock:
            job.running = False
            job.held = None
            if cancelled or job.cancel.is_set():
                return
            if exc is not None:
                job.state = "failed"
                job.error = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
                job.pending, job.pending_bytes = [], 0          # a failed clip frees its RAM at once
                self._cv.notify_all()
                return
            if job.decoded == 0:
                job.state, job.error = "failed", f"file has no frames (declared {job.total})"
                return
            if reader_warning:
                job.warning = reader_warning
            if job.decoded != job.total:
                job.warning = job.warning or (f"file declares {job.total} frames but contains {job.decoded}, "
                                              f"using {job.decoded}")
                job.total = job.decoded
            job.state = "ready"
