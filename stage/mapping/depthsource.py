"""The lines for the Room look "depth" (stage.mapping.depthneon): worked out once for a scan and a mapping, in a program of their own that gives way to the show, and kept in
the state folder. `Source.get` never waits: None until they are there.

    from       <state>/space.npz (a room, with its walls) or <state>/form.npz (a trunk, a bush); without either, round things guessed from the outlines
    to         <state>/depth_lines.npz: key, table, tone, and relief's arrays by name, float16, on the form's own cells

    python -m stage.mapping.depthsource job.json      is that program"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

VERSION = 1                    # another one when the lines are drawn otherwise: they are worked out again
TIME_LIMIT = 900.0
ROOT = Path(__file__).resolve().parents[2]


def walls_of(path):
    """[(normal, a point), ...] when the file has them."""
    with np.load(path, allow_pickle=False) as d:
        w = np.asarray(d["walls"], float) if "walls" in d.files else np.zeros((0, 6))
    return [(r[:3], r[3:]) for r in w if np.isfinite(r).all()] if w.ndim == 2 and w.shape[1] == 6 else []


def form_of(path, size, things):
    from . import forms
    if path is None:
        return forms.guess(tuple(size), [t for t in things if t]), []
    f = forms.load(path)
    if f.size[0] * size[1] != f.size[1] * size[0]:
        raise ValueError(f"the room was measured for {f.size[0]} x {f.size[1]}, and this output is {size[0]} x {size[1]}, another form. Show it full screen on the projector")
    return f, walls_of(path)


def work(path, size, things, out, key):
    """Works the lines out and writes them; the file is there whole or not at all."""
    from . import relief as L, strokes as S
    f, walls = form_of(path, size, things)
    k = f.size[0] / size[0]                                                # the outlines are in the output's pixels, the form has its own
    things = [[np.asarray(q, float) * k for q in t] for t in things]
    r = L.relief(f, walls)
    t, a = S.strokes(f, r, things), S.tone(f, r, things)
    part = Path(str(out) + f".{os.getpid()}.part")
    with open(part, "wb") as h:
        np.savez(h, key=np.array(key), table=t, tone=a.astype(np.float16), **{n: (v if n == "part" else v.astype(np.float16)) for n, v in r._asdict().items()})
    for k in range(20):                                                    # Windows refuses while somebody reads the old one
        try:
            os.replace(part, out)
            return
        except PermissionError:
            if k == 19:
                part.unlink(missing_ok=True)
                raise
            time.sleep(0.1)


def read(out, key):
    """(relief, table, tone), or None when the file is of another scan or mapping."""
    from .relief import Relief
    try:
        with np.load(out, allow_pickle=False) as d:
            if str(d["key"]) != key:
                return None
            return Relief(*(d[n] if n == "part" else d[n].astype(np.float32) for n in Relief._fields)), d["table"].astype(np.float32), d["tone"].astype(np.float32)
    except Exception:                                                      # noqa: BLE001  not there, of another version, or damaged in any way: it is written anew
        return None


def rings_of(sset):
    """The outlines of the things in a mapping: what the lines are drawn on."""
    from .nearfield import outline
    return [o for o in (outline(sset, x) for x in sset.enabled() if x.get("role") == "object") if o]


class Source:
    def __init__(self, threaded=True):
        self.threaded, self.lock = threaded, threading.Lock()
        self.lines, self.error, self.busy = None, "", False
        self._key, self._next, self._look, self._proc, self._folder, self._path = None, None, 0.0, None, None, None
        self._closed, self._have = False, None

    def close(self):
        """No more work: what runs is ended."""
        with self.lock:
            self._closed, self._next, p = True, None, self._proc
        self._kill(p)

    @staticmethod
    def _kill(p):
        if p is not None:
            try:
                p.kill()
            except OSError:
                pass

    def _file(self, folder):
        """(the measured file or None, what says that it is another one). Asked once a second."""
        for n in ("space.npz", "form.npz"):
            try:
                st = (folder / n).stat()
                return folder / n, (n, st.st_mtime_ns, st.st_size)
            except OSError:
                continue
        return None, None

    def get(self, folder, sset, things=rings_of):
        """The newest lines or None. folder: the state folder. things: gives the outlines of a mapping; asked in the thread, on a copy of the mapping, only when it has changed."""
        now = time.monotonic()
        if folder is None or self._closed:
            return None
        if folder != self._folder or now >= self._look:
            self._folder, self._look, self._path = folder, now + 1.0, self._file(folder)
        key = (self._path[1], id(sset), sset.rev, tuple(sset.output))
        if key != self._key:
            from .nearfield import key_of
            if self._key is not None and key[0] != self._key[0]:           # another room: its lines must not lie over this one. (When only the mapping changes the old ones stay until the new ones are there)
                with self.lock:
                    self.lines = self._have = None
            self._key = key
            job = dict(file=self._path, shapes=key_of(sset), size=[int(v) for v in sset.output], folder=folder, things=things)
            with self.lock:
                self._next, start, self.busy = job, not self.busy, True
            if start and self.threaded:
                threading.Thread(target=self._run, name="depth-lines", daemon=True).start()
            elif start:
                self._run()
        with self.lock:
            return self.lines

    def _run(self):
        while True:
            if self.threaded:
                time.sleep(0.6)                                            # somebody drags a corner: the last state counts
            with self.lock:
                job, self._next = self._next, None
                if job is None or self._closed:
                    self.busy = False
                    return
            got, why, key = None, "", None
            try:
                from .nearfield import from_key
                path, stamp = job["file"]
                rings = [[[(round(float(x), 1), round(float(y), 1)) for x, y in q] for q in t] for t in job["things"](from_key(job["shapes"]))]
                if path is None and not any(rings):
                    raise ValueError("there is no scan of the room yet, and no thing in the mapping (a surface whose kind is Object). Scan the room, or outline a thing")
                key = hashlib.sha256(json.dumps([VERSION, stamp, job["size"], rings]).encode()).hexdigest()[:32]
                if key == self._have:                                      # a surface was only chosen, or its brightness changed: the lines are the same
                    continue
                out = job["folder"] / "depth_lines.npz"
                got = read(out, key)
                if got is None:
                    if self.threaded:
                        if not self._program(dict(path=str(path) if path else None, size=job["size"], things=rings, out=str(out), key=key)):
                            continue                                       # another state is wanted already
                    else:
                        work(path, job["size"], rings, out, key)
                    got = read(out, key)
                if got is None:
                    raise ValueError("the lines could not be written")
                from .depthneon import DepthNeon
                got = DepthNeon.prepared(form_of(path, job["size"], rings)[0], *got)      # for the card: here, and not in a frame of the show
            except Exception as ex:                                        # noqa: BLE001  a look must never take the show down
                got, why = None, f"{type(ex).__name__}: {ex}"[:300]
            with self.lock:
                if self._next is None:                                     # (else it is of yesterday already)
                    self.error = why
                    if got is not None:
                        self.lines, self._have = got, key

    def _program(self, job):
        """In a program of its own, below everything else: this takes seconds, and Python's lock would hold the show up. False when it was ended because another state is wanted."""
        out = Path(job["out"])
        for old in out.parent.glob("depth_lines.*"):                        # left behind by a Stage that was killed
            if old.name.endswith((".job.json", ".part")) and time.time() - old.stat().st_mtime > 2 * TIME_LIMIT:
                old.unlink(missing_ok=True)
        file = out.with_name(f"depth_lines.{os.getpid()}.job.json")
        file.write_text(json.dumps(job), encoding="utf-8")
        flags = dict(creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt" else {}
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        p, end = None, time.monotonic() + TIME_LIMIT
        try:
            with tempfile.TemporaryFile() as said:
                p = subprocess.Popen([sys.executable, "-m", "stage.mapping.depthsource", str(file)], cwd=str(ROOT), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=said, env=env, **flags)
                with self.lock:
                    self._proc = p
                while p.poll() is None:
                    with self.lock:
                        other = self._closed or self._next is not None
                    if other or time.monotonic() > end:
                        self._kill(p)
                        p.wait(10)
                        if other:
                            return False
                        raise RuntimeError("it took too long")
                    time.sleep(0.15)
                if p.returncode != 0:
                    said.seek(0)
                    raise RuntimeError(" ".join(said.read().decode("utf-8", "replace").split())[-200:] or "it ended early")
            return True
        finally:
            with self.lock:
                self._proc = None
            if p is not None:
                p.stdin.close()                                            # (as long as it is open the program knows that somebody waits for it)
                Path(str(out) + f".{p.pid}.part").unlink(missing_ok=True)
            file.unlink(missing_ok=True)


def _ends_with_its_stage():
    """When the Stage that wants the lines is gone, its end of the pipe closes, and this program ends too."""
    def wait():
        try:
            while os.read(0, 64):                                          # (not sys.stdin: whoever holds that at the end keeps Python from ending)
                pass
        except OSError:
            pass
        os._exit(3)
    threading.Thread(target=wait, daemon=True).start()


def main(argv, alone=True):
    import cv2
    if alone:
        _ends_with_its_stage()
        if os.name != "nt":
            os.nice(10)
    cv2.setNumThreads(1)
    job = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    work(Path(job["path"]) if job["path"] else None, job["size"], job["things"], Path(job["out"]), job["key"])
    return 0


if __name__ == "__main__":
    try:
        code = main(sys.argv[1:])
    except Exception as ex:                                                # noqa: BLE001  one line that a person can read, for the Stage that waits
        sys.stderr.write(f"{type(ex).__name__}: {ex}")
        code = 1
    sys.stderr.flush()
    os._exit(code)
