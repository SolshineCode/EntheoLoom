"""Import a video or still image into the loop library from the panel: a queue of jobs, each one `python -m loopkit.ingest`.

What it is: `Importer` keeps a short list of jobs. A job starts as "uploading" while the server streams the file to
a temporary name this module chose, becomes "queued", then "running" while one subprocess runs the ingest tool, and
ends "done", "failed" or "cancelled". Jobs run one at a time on a worker thread. The temporary file is deleted when
a job ends either way, and any left over from an earlier run are deleted at start-up.

What it is not: it opens no sockets and touches no library index. When a job finishes it calls `on_done(job)` and
the server decides what to rescan. The client's file name is only a label; it is never used as a path.
"""
import itertools
import math
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import unquote

from loopkit import sidecar as _sc
from loopkit.stills import IMAGE_EXTS

ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXTENSIONS = (".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi")
EXTENSIONS = VIDEO_EXTENSIONS + IMAGE_EXTS   # a still image becomes one clip (loopkit.ingest routes it by extension)
BEAT_CHOICES = (1, 2, 4, 8, 16, 32)
DEFAULT_BEATS = (4, 8, 16)
CLOSURES = ("auto", "crossfade", "pingpong", "exact")
MAX_WAITING = 8
TIME_LIMIT = 30 * 60.0
KEEP_JOBS = 50
LISTED_JOBS = 20
NAME_MAX = 48
FILENAME_MAX = 255
STATES = ("uploading", "queued", "running", "done", "failed", "cancelled")


class QueueFull(Exception):
    """Too many jobs are waiting."""


def clean_filename(raw):
    """The client's file name (already percent-decoded), checked and returned as a label. Raises ValueError for an
    empty one, a path (any separator), a control character, or one that is too long."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("a file name is required")
    if len(raw) > FILENAME_MAX:
        raise ValueError("the file name is too long")
    if any(c in raw for c in "/\\") or any(ord(c) < 32 or ord(c) == 127 for c in raw) or raw.strip() in (".", ".."):
        raise ValueError("the file name must not contain path separators or control characters")
    return raw.strip()


def decode_filename(header):
    """The X-Filename header (percent-encoded UTF-8) -> a checked file name."""
    if header is None:
        raise ValueError("the X-Filename header is required")
    try:
        text = unquote(header, errors="strict")
    except UnicodeDecodeError:
        raise ValueError("X-Filename must be percent-encoded UTF-8") from None
    return clean_filename(text)


def extension_of(filename):
    ext = Path(filename).suffix.lower()
    return ext if ext in EXTENSIONS else None


def clean_name(name, filename):
    """The clip name: the given one, else the file's stem; letters, digits, space, - and _ only, at most 48 characters."""
    base = name if isinstance(name, str) and name.strip() else Path(filename).stem
    text = re.sub(r"[^\w \-]+", " ", base, flags=re.UNICODE)
    text = " ".join(text.replace("_", " ").split()).strip(" -")[:NAME_MAX].strip(" -")
    return text or "import"


def clean_tag_list(text):
    """A comma list -> sidecar-clean tags, always starting with 'imported'."""
    return _sc.clean_tags(["imported"] + str(text or "").split(","))


def parse_beats(text):
    """'4,8,16' -> (4, 8, 16). Only 1, 2, 4, 8, 16, 32 are allowed; an empty text gives the default."""
    parts = [p for p in str(text if text is not None else "").replace(" ", "").split(",") if p]
    if not parts:
        return DEFAULT_BEATS
    out = []
    for p in parts[:12]:
        if not p.isdigit() or int(p) not in BEAT_CHOICES:
            raise ValueError(f"beats must be from {', '.join(map(str, BEAT_CHOICES))}")
        if int(p) not in out:
            out.append(int(p))
    return tuple(sorted(out))


def parse_bpm(text):
    if text is None or str(text).strip() == "":
        return 120.0
    try:
        v = float(text)
    except ValueError:
        raise ValueError("bpm must be a number") from None
    if not math.isfinite(v):
        raise ValueError("bpm must be a number")
    return min(max(v, 20.0), 400.0)


def parse_origin(text):
    """Where the file is from: made, owned or external; empty or absent is None (unknown). Else ValueError."""
    if text is None or str(text) == "":
        return None
    if text not in _sc.ORIGINS:
        raise ValueError(f"origin must be one of {', '.join(_sc.ORIGINS)}")
    return text


def _truthy(v):
    return v is True or (isinstance(v, str) and v.strip().lower() in ("1", "true", "yes"))


def parse_vision(text):
    """The vision-events choice of an import: off (the default), local, agy or both (loopkit.vision). ValueError for anything else."""
    if text is None or str(text) == "":
        return "off"
    if text not in ("off", "local", "agy", "both"):
        raise ValueError("vision events must be one of off, local, agy, both")
    return text


def clean_credit(text):
    """A credit or source line (artist or URL): one line, at most 200 characters (loopkit.sidecar.clean_credit)."""
    return _sc.clean_credit(text if isinstance(text, str) else "")


def parse_closure(text):
    if text is None or str(text).strip() == "":
        return "auto"
    if text not in CLOSURES:
        raise ValueError(f"closure must be one of {', '.join(CLOSURES)}")
    return text


def parse_neon(text):
    """A picture as neon: still or run; None = off. ValueError for anything else."""
    if text is None or text in ("", "off"):
        return None
    if text not in ("still", "run"):
        raise ValueError("neon must be still, run or off")
    return text


def _clip_names(lines):
    """The clip names in the ingest tool's output. A clip line starts at column 0 with its name; indented lines (vision and
    tempo detail) and `label: ...` lines (note:, error:, cut-out:) are not clips."""
    out = []
    for l in lines:
        if not l or l[0].isspace():
            continue
        first = l.split()[0]
        if first.endswith(":"):
            continue
        out.append(first)
    return out


class _Job:
    def __init__(self, jid, filename, name, tags, beats, bpm, closure, origin=None, credit="", vision="off", confirm=False, keep_bpm=False, neon=None):
        self.id, self.filename, self.name = jid, filename, name
        self.tags, self.beats, self.bpm, self.closure = tags, beats, bpm, closure
        self.origin, self.credit, self.vision, self.confirm, self.keep_bpm = origin, credit, vision, confirm, keep_bpm
        self.neon = neon
        self.bpm_given = True            # False: none was typed, so ingest reads the tempo from the picture
        self.state, self.clips, self.lines, self.error = "uploading", [], [], None
        self.path = None
        self.t0, self.t1 = time.monotonic(), None
        self.cancel = False
        self.proc = None

    def as_dict(self):
        end = self.t1 if self.t1 is not None else time.monotonic()
        return dict(id=self.id, filename=self.filename, name=self.name, state=self.state, clips=list(self.clips),
                    lines=list(self.lines), error=self.error, seconds=round(end - self.t0, 1), vision=self.vision,
                    keep_bpm=self.keep_bpm)


class Importer:
    def __init__(self, library_root, work_dir, popen=subprocess.Popen, on_done=None, python=sys.executable,
                 time_limit=TIME_LIMIT, max_waiting=MAX_WAITING):
        self.library_root, self.work_dir = Path(library_root), Path(work_dir)
        self._popen, self.on_done, self.python = popen, on_done, python
        self.time_limit, self.max_waiting = float(time_limit), int(max_waiting)
        self._ids = itertools.count(1)
        self._jobs = {}
        self._cond = threading.Condition()
        self._closed = False
        self._worker = None
        self._clear_work_dir()

    # ------------------------------------------------------------------ files
    def _clear_work_dir(self):
        """Delete what an earlier run left behind (uploads that never finished or were never cleaned)."""
        try:
            self.work_dir.mkdir(parents=True, exist_ok=True)
            for p in self.work_dir.iterdir():
                if p.is_file():
                    try:
                        p.unlink()
                    except OSError:
                        pass
        except OSError:
            pass

    def new_temp_path(self, ext):
        """A fresh temporary path in the work folder. The name is made here, never taken from a client."""
        return self.work_dir / f"{os.urandom(8).hex()}{ext if ext in EXTENSIONS else '.bin'}"

    @staticmethod
    def _delete(path):
        if path is not None:
            try:
                Path(path).unlink()
            except OSError:
                pass

    # ------------------------------------------------------------------ jobs
    def begin(self, filename, name=None, tags="", beats=None, bpm=None, closure=None, origin=None, credit=None,
              vision_events=None, confirm_external=None, keep_bpm=None, neon=None):
        """Register an upload in progress and return its job id. Raises QueueFull and ValueError."""
        filename = clean_filename(filename)
        if extension_of(filename) is None:
            raise ValueError("unsupported file type")
        clean = (clean_name(name, filename), clean_tag_list(tags), parse_beats(beats), parse_bpm(bpm), parse_closure(closure),
                 parse_origin(origin), clean_credit(credit), parse_vision(vision_events))
        if clean[-1] in ("agy", "both") and not _truthy(confirm_external):
            raise ValueError("vision events with agy send the frames outside this computer: confirm_external is required")
        neon = parse_neon(neon)
        if neon and extension_of(filename) not in IMAGE_EXTS:
            raise ValueError("neon is made from a picture, not from a video")
        with self._cond:
            waiting = sum(1 for j in self._jobs.values() if j.state in ("uploading", "queued"))
            if waiting >= self.max_waiting:
                raise QueueFull(f"at most {self.max_waiting} imports may wait")
            job = _Job(next(self._ids), filename, *clean, confirm=_truthy(confirm_external), keep_bpm=_truthy(keep_bpm), neon=neon)
            job.bpm_given = not (bpm is None or str(bpm).strip() == "")
            self._jobs[job.id] = job
            self._trim()
            return job.id

    def queue(self, jid, path):
        """The upload is complete: the job may run."""
        with self._cond:
            job = self._jobs[jid]
            if self._closed or job.cancel:
                self._delete(path)
                self._finish(job, "cancelled")
                return
            job.path, job.state = Path(path), "queued"
            self._start_worker()
            self._cond.notify_all()

    def abort(self, jid, error):
        """The upload failed or was dropped."""
        with self._cond:
            job = self._jobs.get(jid)
            if job is not None and job.state == "uploading":
                self._delete(job.path)
                job.error = error
                self._finish(job, "failed")

    def add(self, path, filename, name=None, tags="", beats=None, bpm=None, closure=None, origin=None, credit=None,
            vision_events=None, confirm_external=None, keep_bpm=None, neon=None):
        """Queue a file that is already on disk. Returns the job id."""
        jid = self.begin(filename, name, tags, beats, bpm, closure, origin, credit, vision_events, confirm_external, keep_bpm, neon)
        self.queue(jid, path)
        return jid

    def jobs(self):
        with self._cond:
            ordered = sorted(self._jobs.values(), key=lambda j: j.id, reverse=True)[:LISTED_JOBS]
            return [j.as_dict() for j in ordered]

    def cancel(self, jid):
        """Cancel a waiting job or kill a running one. Returns the job's new state, or None for an unknown id."""
        with self._cond:
            job = self._jobs.get(jid)
            if job is None:
                return None
            if job.state in ("uploading", "queued"):
                job.cancel = True
                if job.state == "queued":
                    self._delete(job.path)
                    self._finish(job, "cancelled")
            elif job.state == "running":
                job.cancel = True
                self._kill(job)
            return job.state

    def close(self):
        with self._cond:
            self._closed = True
            for job in self._jobs.values():
                job.cancel = True
                if job.state == "running":
                    self._kill(job)
                elif job.state == "queued":
                    self._delete(job.path)
                    self._finish(job, "cancelled")
            self._cond.notify_all()
            worker = self._worker
        if worker is not None:
            worker.join(3.0)

    # ------------------------------------------------------------------ internals
    def _trim(self):
        if len(self._jobs) > KEEP_JOBS:
            for jid in sorted(self._jobs)[:len(self._jobs) - KEEP_JOBS]:
                if self._jobs[jid].state not in ("uploading", "queued", "running"):
                    del self._jobs[jid]

    def _finish(self, job, state):
        """Call with the lock held."""
        job.state, job.t1 = state, time.monotonic()
        cb = self.on_done
        if cb is not None:
            threading.Thread(target=self._notify, args=(cb, job.as_dict()), daemon=True, name="stage-import-done").start()

    @staticmethod
    def _notify(cb, info):
        try:
            cb(info)
        except Exception:
            pass

    def _kill(self, job):
        proc = job.proc
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass

    def _start_worker(self):
        if self._worker is None:
            self._worker = threading.Thread(target=self._work, name="stage-importer", daemon=True)
            self._worker.start()

    def _work(self):
        while True:
            with self._cond:
                job = None
                while job is None:
                    if self._closed:
                        return
                    job = next((j for j in sorted(self._jobs.values(), key=lambda j: j.id) if j.state == "queued"), None)
                    if job is None:
                        self._cond.wait()
                job.state = "running"
            self._run(job)

    def command(self, job):
        argv = [self.python, "-m", "loopkit.ingest", str(job.path), "--library", str(self.library_root),
                f"--name={job.name}"]
        argv += [f"--tag={t}" for t in job.tags]
        argv += ["--beats", ",".join(map(str, job.beats)), "--closure", job.closure]
        if job.bpm_given:                            # else ingest reads the tempo from the picture's own motion
            argv += ["--bpm", repr(job.bpm)]
        if job.origin:
            argv.append(f"--origin={job.origin}")
        if job.vision != "off":                      # opt-in per import (agy sends the frames to an external service)
            argv += ["--vision-events", job.vision]
            if job.vision in ("agy", "both"):
                argv.append("--confirm-external")
            if job.keep_bpm:                         # the person's "keep my BPM" box: the key points do not replace the tempo
                argv.append("--keep-bpm")
        if job.neon:
            argv.append(f"--neon={job.neon}")
        if job.credit:
            argv.append(f"--credit={job.credit}")    # glued to its option: a credit starting with '-' stays a value
        return argv

    def _run(self, job):
        kw = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                  encoding="utf-8", errors="replace", cwd=str(ROOT))
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        timed_out = []
        timer = None
        error, code = None, None
        try:
            proc = self._popen(self.command(job), **kw)
            with self._cond:
                job.proc = proc
                if job.cancel:
                    self._kill(job)

            def limit():
                timed_out.append(True)
                self._kill(job)
            timer = threading.Timer(self.time_limit, limit)
            timer.daemon = True
            timer.start()
            for line in proc.stdout:
                line = line.rstrip("\r\n")
                if line.strip():
                    with self._cond:
                        job.lines.append(line[:300])
                        del job.lines[:-200]
            code = proc.wait()
        except Exception as ex:
            error = f"could not run the import tool: {type(ex).__name__}: {ex}"[:200]
        finally:
            if timer is not None:
                timer.cancel()
            self._delete(job.path)
        with self._cond:
            job.proc = None
            if job.cancel:
                state = "cancelled"
            elif timed_out:
                state, job.error = "failed", f"the import took longer than {int(self.time_limit // 60)} minutes and was stopped"
            elif error is not None:
                state, job.error = "failed", error
            elif code == 0:
                state = "done"
                job.clips = _clip_names(job.lines)
            else:
                state = "failed"
                last = next((l for l in reversed(job.lines) if l.strip()), "")
                job.error = (last or f"the import tool stopped with code {code}")[:200]
            self._finish(job, state)
