"""The "Get starter loops" job behind the panel button: one background run of `entheoloom.starter.install`.

What it is: `StarterJob` holds the state of at most one download (idle, running, done or failed), runs it on a worker
thread with the installer's progress callback, and when it has finished calls `after()` (the server rescans the
library there) before it reports "done", so the clips are listed by the time the panel sees it. `check()` reads only
the manifest, for the confirm sheet (size, licence, count, and whether the disk has the room). `cancel()` ends the run between two pieces
of a file; a clip is either whole in the library or not there at all, so starting again goes on where it stopped.

What it is not: it opens no listening sockets and never touches the library index itself.
"""
import shutil
import threading
import urllib.error
from pathlib import Path

from entheoloom import starter as _st


FIRST_LIST = 4              # as soon as this many loops are there they are listed, so a show can start before the rest is
GIVE_UP_AFTER = 3           # clips in a row that cannot be reached: the connection is gone
MB = 1024.0 ** 2


def free_bytes(folder):
    """Free space on the disk that holds `folder` (which may not exist yet), or None."""
    p = Path(folder).resolve()
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return None


class NoRoom(Exception):
    reason = "disk"
    why = "not enough free space on the disk"


class Busy(Exception):
    """A download is already running."""


def _offline(ex):
    """True when the pack could not be reached at all (no network, DNS, refused, timed out), not when it answered badly."""
    if isinstance(ex, urllib.error.HTTPError):
        return False
    return isinstance(ex, (urllib.error.URLError, OSError))


def _why(ex):
    if isinstance(ex, urllib.error.HTTPError):
        return f"the starter pack server answered {ex.code}"
    if isinstance(ex, urllib.error.URLError):
        return f"could not reach the starter pack: {ex.reason}"[:200]
    return str(ex)[:200] or type(ex).__name__


class StarterJob:
    def __init__(self, library_root, url, after=None):
        self.library_root, self.url, self.after = library_root, url, after
        self._lock = threading.Lock()
        self._thread = None
        self._cancel = threading.Event()
        self._what = dict(groups=(), base=True)
        self._state = self._blank("idle")

    @staticmethod
    def _blank(state):
        return dict(state=state, done=0, total=0, current=None, installed=[], skipped=[], failed=[], licence=None,
                    licence_url=None, mb=None, error=None, offline=False, reason=None, got_mb=0.0, ready=0)

    def state(self):
        with self._lock:
            s = dict(self._state)
            for k in ("installed", "skipped", "failed"):
                s[k] = list(s[k])
            return s

    def check(self, groups=(), base=True):
        """The manifest's summary for what is asked: {clips, mb, licence, licence_url, missing, missing_mb, need_mb, free_mb, groups: [{id, title, words, lean,
        clips, mb, missing, missing_mb}]}. Raises (ValueError or OSError) with `offline` set."""
        try:
            m = _st.read_manifest(self.url)
        except Exception as ex:
            ex.offline = _offline(ex)
            ex.why = _why(ex)
            raise
        todo, free = _st.missing(m, self.library_root, groups, base), free_bytes(self.library_root)
        size = lambda clips: round(sum(c["bytes"] for c in clips) / MB, 3)      # noqa: E731
        more = []
        for g in m.get("groups", []):
            left = _st.missing(m, self.library_root, [g["id"]], False)
            more.append(dict(id=g["id"], title=g["title"][:80], words=str(g.get("words", ""))[:400], lean=g.get("lean") is True, clips=len(g["clips"]), mb=size(g["clips"]), missing=len(left),
                             missing_mb=size(left)))
        return dict(clips=len(m["clips"]), mb=round(_st.total_mb(m), 3), licence=m.get("licence"),
                    licence_url=m.get("licence_url"), missing=len(todo), missing_mb=round(sum(c["bytes"] for c in todo) / MB, 3),
                    need_mb=round(_st.room_needed(todo) / MB, 1), free_mb=None if free is None else round(free / MB, 1), groups=more)

    def start(self, groups=(), base=True):
        """`groups`: ids of further groups of the pack; `base=False` leaves the pack itself out."""
        with self._lock:
            if self._state["state"] == "running":
                raise Busy("the starter loops are already downloading")
            self._state = self._blank("running")
            self._cancel.clear()
            self._what = dict(groups=tuple(groups), base=bool(base))
            self._thread = threading.Thread(target=self._run, name="stage-starter", daemon=True)
            self._thread.start()

    def cancel(self):
        """Ask the running download to stop (nothing happens when none runs)."""
        self._cancel.set()

    def _set(self, **kw):
        with self._lock:
            self._state.update(kw)

    def _progress(self, slug, i, n):
        self._set(current=slug, done=i - 1, total=n)

    def _list(self):
        """The clips so far are read into the library."""
        if self.after is not None:
            try:
                self.after()
            except Exception:
                pass

    def _run(self):
        try:
            info = self.check(**self._what)
            self._set(licence=info["licence"], licence_url=info["licence_url"], mb=info["missing_mb"], total=info["clips"])
            if info["free_mb"] is not None and info["free_mb"] < info["need_mb"]:
                raise NoRoom()
            before, new = [0.0], []

            def tick(n):
                if self._cancel.is_set():
                    raise _st.Cancelled()
                self._set(got_mb=round(before[0] + n / MB, 3))

            def one(slug):
                new.append(slug)
                before[0] = self.state()["got_mb"]
                if len(new) == FIRST_LIST:
                    self._list()
                    self._set(ready=FIRST_LIST)
            res = _st.install(self.url, self.library_root, progress=self._progress, tick=tick, installed_one=one,
                              give_up_after=GIVE_UP_AFTER, **self._what)
        except _st.Cancelled:
            if new:
                self._list()
            self._set(state="cancelled", current=None, reason="cancelled", installed=list(new), ready=len(new))
            return
        except Exception as ex:
            res = getattr(ex, "result", None)
            if res is not None and res.installed:                # the connection went away half way: keep what came
                self._set(installed=list(res.installed), skipped=list(res.skipped), failed=[list(f) for f in res.failed])
                self._list()
                self._set(ready=len(res.installed))
            offline = bool(getattr(ex, "offline", _offline(ex)))
            self._set(state="failed", current=None, error=getattr(ex, "why", None) or _why(ex), offline=offline,
                      reason=getattr(ex, "reason", None) if isinstance(ex, (NoRoom, _st.Stopped)) else "offline" if offline else None)
            return
        self._set(installed=list(res.installed), skipped=list(res.skipped), failed=[list(f) for f in res.failed],
                  current=None, done=len(res.installed) + len(res.failed) + len(res.skipped),
                  total=len(res.installed) + len(res.failed) + len(res.skipped))
        if res.installed:
            self._list()
            self._set(ready=len(res.installed))
        failed_all = bool(res.failed) and not res.installed and not res.skipped
        self._set(state="failed" if failed_all else "done",
                  error=("no clip could be installed: " + res.failed[0][1])[:200] if failed_all else None)
