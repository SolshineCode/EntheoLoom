"""The "Get starter loops" job behind the panel button: one background run of `entheoloom.starter.install`.

What it is: `StarterJob` holds the state of at most one download (idle, running, done or failed), runs it on a worker
thread with the installer's progress callback, and when it has finished calls `after()` (the server rescans the
library there) before it reports "done", so the clips are listed by the time the panel sees it. `check()` reads only
the manifest, for the confirm sheet (size, licence, count).

What it is not: it opens no listening sockets and never touches the library index itself.
"""
import threading
import urllib.error

from entheoloom import starter as _st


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
        self._state = self._blank("idle")

    @staticmethod
    def _blank(state):
        return dict(state=state, done=0, total=0, current=None, installed=[], skipped=[], failed=[], licence=None,
                    licence_url=None, mb=None, error=None, offline=False)

    def state(self):
        with self._lock:
            s = dict(self._state)
            for k in ("installed", "skipped", "failed"):
                s[k] = list(s[k])
            return s

    def check(self):
        """The manifest's summary: {clips, mb, licence, licence_url}. Raises (ValueError or OSError) with `offline` set."""
        try:
            m = _st.read_manifest(self.url)
        except Exception as ex:
            ex.offline = _offline(ex)
            ex.why = _why(ex)
            raise
        return dict(clips=len(m["clips"]), mb=round(_st.total_mb(m), 3), licence=m.get("licence"),
                    licence_url=m.get("licence_url"))

    def start(self):
        with self._lock:
            if self._state["state"] == "running":
                raise Busy("the starter loops are already downloading")
            self._state = self._blank("running")
            self._thread = threading.Thread(target=self._run, name="stage-starter", daemon=True)
            self._thread.start()

    def _set(self, **kw):
        with self._lock:
            self._state.update(kw)

    def _progress(self, slug, i, n):
        self._set(current=slug, done=i - 1, total=n)

    def _run(self):
        try:
            info = self.check()
            self._set(licence=info["licence"], licence_url=info["licence_url"], mb=info["mb"], total=info["clips"])
            res = _st.install(self.url, self.library_root, progress=self._progress)
        except Exception as ex:
            self._set(state="failed", current=None, error=getattr(ex, "why", None) or _why(ex),
                      offline=bool(getattr(ex, "offline", _offline(ex))))
            return
        self._set(installed=list(res.installed), skipped=list(res.skipped), failed=[list(f) for f in res.failed],
                  current=None, done=len(res.installed) + len(res.failed) + len(res.skipped),
                  total=len(res.installed) + len(res.failed) + len(res.skipped))
        if res.installed and self.after is not None:
            try:
                self.after()
            except Exception:
                pass
        failed_all = bool(res.failed) and not res.installed and not res.skipped
        self._set(state="failed" if failed_all else "done",
                  error=("no clip could be installed: " + res.failed[0][1])[:200] if failed_all else None)
