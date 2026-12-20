"""Vision events for clips already in the library: a small background queue (one analysis at a time, never on the
render thread), with status for the panel, the control command and the HTTP routes to poll. See loopkit.vision.

A job is {id, clip, backend (local | agy | both), state (queued | running | done | failed), step (what it is doing now),
status (ok | failed, once done), events, title, note, seconds}. agy and both send the clip's frames to an external service,
so `submit` refuses them unless `confirm_external` is exactly True, whoever asks (the panel's consent box, an agent, a script)."""
import collections
import itertools
import re
import threading
import time
from pathlib import Path

from loopkit import library as _lib
from loopkit import sidecar as _sc
from loopkit import beatmap as _bm
from loopkit import vision as _vz

MAX_WAITING = 8
KEEP_JOBS = 24
_SLUG = re.compile(r"[A-Za-z0-9._-]{1,128}")


class QueueFull(RuntimeError):
    pass


def summary(blk):
    """A short, JSON-safe description of a stored `vision` block (for status and `show`), or None."""
    if not isinstance(blk, dict):
        return None
    a = blk.get("anchor")
    other = blk.get("other")
    return dict(status=blk.get("status"), backend=blk.get("backend"), model=blk.get("model"), title=blk.get("title", ""),
                description=blk.get("description", ""), tags=list(blk.get("tags", [])), events=list(blk.get("events", [])),
                anchor=a, latency_s=blk.get("latency_s"), note=blk.get("note", ""),
                other=None if not isinstance(other, dict) else dict(backend=other.get("backend"), status=other.get("status"),
                                                                    events=len(other.get("events", [])), latency_s=other.get("latency_s")),
                agreement=blk.get("agreement"))


class VisionJobs:
    def __init__(self, library_root, annotate=_vz.annotate_clip, resolve=None, on_done=None, max_waiting=MAX_WAITING):
        self.root = Path(library_root)
        self._annotate, self._resolve, self.on_done, self.max_waiting = annotate, resolve, on_done, int(max_waiting)
        self._ids = itertools.count(1)
        self._jobs = collections.OrderedDict()
        self._cond = threading.Condition()
        self._closed, self._worker = False, None

    # ------------------------------------------------------------------ clips
    def _sidecar(self, clip):
        slug = clip
        if self._resolve is not None:
            try:
                slug = self._resolve(clip) or clip
            except Exception:
                slug = clip
        if not (isinstance(slug, str) and _SLUG.fullmatch(slug)) or slug in (".", ".."):
            raise ValueError("not a clip name")
        sp = _lib.clip_paths(self.root, slug).sidecar
        if not sp.is_file():
            raise ValueError(f"no clip {slug!r} in the library")
        return slug, sp

    def show(self, clip):
        _, sp = self._sidecar(clip)
        return summary(_vz.show_clip(sp))

    def clear(self, clip):
        _, sp = self._sidecar(clip)
        return _vz.clear_clip(sp)

    def tempo(self, clip):
        """The clip's tempo as it stands: bpm, beats, where it came from and the entered one if the key points replaced it."""
        _, sp = self._sidecar(clip)
        d = _sc.load(sp)
        return dict(bpm=d["bpm"], beats=d["beats"], bpm_source=d.get("bpm_source", "entered"), bpm_entered=d.get("bpm_entered"),
                    beats_entered=d.get("beats_entered"), frames=d["frames"], fps=d["fps"]["num"] / float(d["fps"]["den"]))

    def beatmap(self, clip, bpm=None):
        """The stored beat map (None when there is none) with the clip's tempo. With `bpm` the same key frames re-snapped on that
        tempo as a preview only: nothing is stored (set_beatmap stores)."""
        _, sp = self._sidecar(clip)
        d = _sc.load(sp)
        bm = d.get("beatmap")
        if bm is None:
            return None
        if bpm is not None:
            bm = _bm.resnap(bm, float(bpm), d["frames"], d["fps"]["num"] / float(d["fps"]["den"]))
        return dict(bm, tempo_now=self.tempo(clip))

    def set_beatmap(self, clip, points=None, confirm=None, bpm=None, offset=None):
        _, sp = self._sidecar(clip)
        bm = _vz.set_beatmap(sp, points=points, confirm=confirm, bpm=bpm, offset=offset)
        self._changed()
        return bm

    def restore_bpm(self, clip):
        _, sp = self._sidecar(clip)
        ok = _vz.restore_bpm(sp)
        if ok:
            self._changed()
        return ok

    def _changed(self):
        cb = self.on_done
        if cb is not None:
            try:
                cb(dict(state="done"))
            except Exception:
                pass

    def strip(self, clip, n=12, width=160):
        """A JPEG strip of `n` frames of the clip (for the key-point editor), made with ffmpeg; cached per clip file."""
        _, sp = self._sidecar(clip)
        d = _sc.load(sp)
        return _vz.frame_strip(sp.with_name(d["video"]), d["frames"], d["fps"]["num"] / float(d["fps"]["den"]), n, width)

    # ------------------------------------------------------------------ jobs
    def submit(self, clip, backend, confirm_external=False, model=None, keep_bpm=False):
        """Queue an analysis (or a re-analysis) and return its job id. ValueError for a bad clip or backend,
        vision.ConsentError for agy or both without confirm_external is True, QueueFull when too many wait."""
        try:
            backend = _vz.parse_backend(backend)
        except ValueError:
            raise ValueError("backend must be local, agy or both") from None
        if backend == "off":
            raise ValueError("backend must be local, agy or both")
        _vz.check_consent(backend, confirm_external is True)
        slug, _ = self._sidecar(clip)
        with self._cond:
            if self._closed:
                raise RuntimeError("closed")
            waiting = sum(1 for j in self._jobs.values() if j["state"] in ("queued", "running"))
            if waiting >= self.max_waiting:
                raise QueueFull(f"at most {self.max_waiting} analyses may wait")
            jid = next(self._ids)
            self._jobs[jid] = dict(id=jid, clip=slug, backend=backend, state="queued", step="waiting", status=None, events=0,
                                   title="", note="", t0=time.monotonic(), t1=None, model=model, keep_bpm=bool(keep_bpm is True))
            while len(self._jobs) > KEEP_JOBS:
                self._jobs.popitem(last=False)
            if self._worker is None:
                self._worker = threading.Thread(target=self._work, name="stage-vision", daemon=True)
                self._worker.start()
            self._cond.notify_all()
            return jid

    def jobs(self):
        """Newest first, JSON-safe."""
        with self._cond:
            out = []
            for j in reversed(self._jobs.values()):
                end = j["t1"] if j["t1"] is not None else time.monotonic()
                out.append({k: v for k, v in j.items() if k not in ("t0", "t1", "model", "keep_bpm")} | dict(seconds=round(end - j["t0"], 1)))
            return out

    def active(self):
        with self._cond:
            return any(j["state"] in ("queued", "running") for j in self._jobs.values())

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def _set(self, job, **kw):
        with self._cond:
            job.update(kw)

    def _work(self):
        while True:
            with self._cond:
                job = None
                while job is None:
                    if self._closed:
                        return
                    job = next((j for j in self._jobs.values() if j["state"] == "queued"), None)
                    if job is None:
                        self._cond.wait(0.5)
                job["state"], job["step"] = "running", "starting"
            try:
                _, sp = self._sidecar(job["clip"])
                blk = self._annotate(sp, job["backend"], write=True, model=job["model"], keep_bpm=job["keep_bpm"],
                                     progress=lambda s, j=job: self._set(j, step=str(s)[:80]))
                self._set(job, state="done", step="finished", status=blk.get("status"), events=len(blk.get("events", [])),
                          title=blk.get("title", ""), note=blk.get("note", ""), t1=time.monotonic())
            except Exception as ex:                        # a crash is a failed job; the worker carries on
                self._set(job, state="failed", step="failed", status="failed", note=f"{type(ex).__name__}: {ex}"[:200], t1=time.monotonic())
            cb = self.on_done
            if cb is not None:
                try:
                    cb(dict(job))
                except Exception:
                    pass
