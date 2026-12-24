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
import threading
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

VERSION = 1                    # another one when the lines are drawn otherwise: they are worked out again
TIME_LIMIT = 900.0
ROOT = Path(__file__).resolve().parents[2]


class Lines(NamedTuple):
    form: object               # stage.mapping.forms.Form
    relief: object
    table: object
    tone: object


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
        raise ValueError(f"the room was measured for {f.size[0]} x {f.size[1]}, not {size[0]} x {size[1]}")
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
    os.replace(part, out)


def read(out, key):
    """(relief, table, tone), or None when the file is of another scan or mapping."""
    from .relief import Relief
    try:
        with np.load(out, allow_pickle=False) as d:
            if str(d["key"]) != key:
                return None
            return Relief(*(d[n] if n == "part" else d[n].astype(np.float32) for n in Relief._fields)), d["table"].astype(np.float32), d["tone"].astype(np.float32)
    except (OSError, ValueError, KeyError, EOFError):
        return None


class Source:
    def __init__(self, threaded=True):
        self.threaded, self.lock = threaded, threading.Lock()
        self.lines, self.error, self.busy = None, "", False
        self._key, self._next, self._look, self._proc, self._folder, self._path = None, None, 0.0, None, None, None

    def close(self):
        """No more work: what runs is ended."""
        with self.lock:
            self._next, p = None, self._proc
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

    def get(self, folder, sset, things):
        """The newest lines or None. folder: the state folder. things: a function that gives [[ring, ...], ...], asked only when the mapping has changed."""
        now = time.monotonic()
        if folder is None:
            return None
        if folder != self._folder or now >= self._look:
            self._folder, self._look, self._path = folder, now + 1.0, self._file(folder)
        key = (self._path[1], id(sset), sset.rev, tuple(sset.output))
        if key != self._key:
            if self._key is not None and key[0] != self._key[0]:           # another room: its lines must not lie over this one. (When only the mapping changes the old ones stay until the new ones are there)
                with self.lock:
                    self.lines = None
            self._key = key
            rings = [[[(round(float(x), 1), round(float(y), 1)) for x, y in q] for q in t] for t in things()]
            text = json.dumps([VERSION, self._path[1], list(sset.output), rings])
            job = dict(path=str(self._path[0]) if self._path[0] else None, size=[int(v) for v in sset.output], things=rings, out=str(folder / "depth_lines.npz"),
                       key=hashlib.sha256(text.encode()).hexdigest()[:32])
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
                if job is None:
                    self.busy = False
                    return
            got, why = None, ""
            try:
                out, path = Path(job["out"]), Path(job["path"]) if job["path"] else None
                got = read(out, job["key"])
                if got is None:
                    if self.threaded:
                        self._program(job)
                    else:
                        work(path, job["size"], job["things"], out, job["key"])
                    got = read(out, job["key"])
                if got is None:
                    raise ValueError("the lines could not be written")
                got = Lines(form_of(path, job["size"], job["things"])[0], *got)
            except Exception as ex:                                        # noqa: BLE001  a look must never take the show down
                got, why = None, f"{type(ex).__name__}: {ex}"[:200]
            with self.lock:
                if self._next is None:                                     # (else it is of yesterday already)
                    self.lines, self.error = got if got is not None else self.lines, why

    def _program(self, job):
        """In a program of its own, below everything else: this takes seconds, and Python's lock would hold the show up."""
        file = Path(job["out"]).with_suffix(".job.json")
        file.write_text(json.dumps(job), encoding="utf-8")
        flags = dict(creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt" else {}
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        p = subprocess.Popen([sys.executable, "-m", "stage.mapping.depthsource", str(file)], cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env, **flags)
        with self.lock:
            self._proc = p
        try:
            _, err = p.communicate(timeout=TIME_LIMIT)
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            raise RuntimeError("it took too long") from None
        finally:
            with self.lock:
                self._proc = None
            file.unlink(missing_ok=True)
        if p.returncode != 0:
            raise RuntimeError(" ".join((err or b"").decode("utf-8", "replace").split())[-160:] or "it ended early")


def main(argv):
    import cv2
    cv2.setNumThreads(1)
    job = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    work(Path(job["path"]) if job["path"] else None, job["size"], job["things"], Path(job["out"]), job["key"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
