"""Trying ISF shaders out away from the show.

`python -m stage.isf_check FOLDER` reads file names (relative to FOLDER), one a line, and answers each with one JSON line:
{"file", "ok", "reason"?, "ms", "compile_ms", "blank"}. It has its own process and graphics context, so a shader that
breaks the driver, never ends or takes a second to compile cannot stop the show (the two still share the graphics card: a very
slow one can cost it frames until its time is up); and because graphics drivers keep what
they have compiled, the show's own compile afterwards is quick.

`Checker` runs that process for a live show: `want(name)` moves a shader to the front, `verdict(name)` answers None until
it has been tried. Both only touch dicts and may be called every frame.
"""
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import isf as _isf

TIMEOUT, START_TIMEOUT = 10.0, 60.0       # seconds without an answer before a shader counts as endless; for the process to start
ROOT = Path(__file__).resolve().parents[1]


def popen(folder):
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONIOENCODING="utf-8")
    return subprocess.Popen([sys.executable, "-m", "stage.isf_check", str(Path(folder).resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, cwd=str(ROOT), env=env, creationflags=flags)


class Runner:
    """The process, started when needed and started again after a shader has broken or hung it."""

    def __init__(self, folder, start=popen, timeout=TIMEOUT, start_timeout=START_TIMEOUT):
        self.folder, self._start, self.timeout, self.start_timeout = folder, start, timeout, start_timeout
        self.proc = self._lines = None

    def _open(self):
        self.proc = self._start(self.folder)
        self._lines = q = queue.Queue()

        def read(out):
            try:
                for line in out:
                    q.put(line)
            except (OSError, ValueError):
                pass
            q.put(None)
        threading.Thread(target=read, args=(self.proc.stdout,), daemon=True, name="stage-isf-read").start()
        self._get(self.start_timeout)                          # "ready", or why there is no graphics context

    def _get(self, timeout):
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError from None
        if line is None:
            raise EOFError
        return json.loads(line)

    def check(self, rel):
        """The verdict on one file (its path inside the folder)."""
        try:
            if self.proc is None:
                self._open()
        except Exception as ex:                                                      # noqa: BLE001
            self.close()
            return dict(ok=False, broken=True, reason=f"the shader checker could not start ({type(ex).__name__})")
        try:
            self.proc.stdin.write((json.dumps(rel) + "\n").encode())
            self.proc.stdin.flush()
            return self._get(self.timeout)
        except TimeoutError:
            why = f"no picture after {self.timeout:.0f} s: too slow, or it never ends"
        except Exception:                                                            # noqa: BLE001
            why = "it broke the graphics driver's process"
        self.close()
        return dict(ok=False, reason=why)

    def close(self):
        p, self.proc = self.proc, None
        if p is not None:
            for fn in (lambda: p.kill(), lambda: p.stdin.close(), lambda: p.wait(timeout=5), lambda: p.stdout.close()):
                try:
                    fn()
                except Exception:                                                    # noqa: BLE001
                    pass


class Checker:
    def __init__(self, runner=Runner, pause=0.05):
        self._runner, self.pause = runner, pause
        self._verdicts = {}                                    # sig -> verdict (a file that did not change is not tried again)
        self._sig, self._first, self._lib = {}, [], None
        self._go, self._closed, self._thread, self._cur = threading.Event(), False, None, None

    def start(self, lib):
        """A new library: try every shader in it, one after the other."""
        self._sig = {n: s.sig for n, s in lib.shaders.items()}
        self._first, self._lib = [], lib
        self._go.set()
        if self._thread is None and not self._closed:
            self._thread = threading.Thread(target=self._work, daemon=True, name="stage-isf-check")
            self._thread.start()

    def want(self, name):
        if name not in self._first:
            self._first.append(name)

    def verdict(self, name):
        return self._verdicts.get(self._sig.get(name))

    def _next(self):
        lib = self._lib
        for n in list(self._first) + list(lib.shaders if lib is not None else ()):
            s = lib.shaders.get(n) if lib is not None else None
            if s is not None and s.sig not in self._verdicts:
                return lib, s
        return lib, None

    def _work(self):
        runner = None
        try:
            while not self._closed:
                lib, s = self._next()
                if s is None:
                    if runner is not None:                     # all done: the process goes, a rescan brings a new one
                        runner.close()
                        runner = None
                    self._go.wait()
                    self._go.clear()
                    continue
                if runner is None or runner.folder != lib.folder:
                    if runner is not None:
                        runner.close()
                    runner = self._cur = self._runner(lib.folder)
                try:
                    rel = s.path.relative_to(lib.folder).as_posix()
                    self._verdicts[s.sig] = runner.check(rel)
                except Exception as ex:                                              # noqa: BLE001
                    self._verdicts[s.sig] = dict(ok=False, reason=f"could not be checked ({type(ex).__name__})")
                time.sleep(self.pause)
        finally:
            if runner is not None:
                runner.close()

    def close(self):
        self._closed = True
        self._go.set()
        if self._cur is not None:
            self._cur.close()                                  # ends a check that is still going
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def main(argv=None):
    folder = Path((argv or sys.argv[1:])[0]).resolve()
    out = sys.stdout
    import moderngl
    ctx = moderngl.create_standalone_context(require=330)
    from .render import isf_gl
    print(json.dumps(dict(ready=True, renderer=str(ctx.info.get("GL_RENDERER")))), file=out, flush=True)
    for line in sys.stdin:
        rel = json.loads(line)
        try:
            p = (folder / rel).resolve()
            if not p.is_relative_to(folder):
                raise _isf.IsfError("outside the isf folder")
            v = isf_gl.probe(ctx, _isf.parse(p, folder))
        except _isf.IsfError as ex:
            v = dict(ok=False, reason=str(ex))
        except Exception as ex:                                                      # noqa: BLE001
            v = dict(ok=False, reason=f"could not be tried ({type(ex).__name__})")
        print(json.dumps(dict(v, file=rel)), file=out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
