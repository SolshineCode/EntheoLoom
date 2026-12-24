"""The hands' recognition in a process of its own, so that the show never waits for it: the drawing shares its interpreter with nobody, and the networks get one processor thread for each
hand and not all of them, below normal priority.

    Apart(model file)         started by the desk when a person switches the camera on, ended when it goes off (or when Stage ends: its input closes then)
        look(bgr, t, c)       what stage.livehands.desk.look gives, worked out over there. c: the desk's settings. Blocks this thread, not the interpreter
        close()               ends it. From any thread

The picture lies in memory that both processes share; it is written over by the next one, and nothing of it reaches a disk or a network. What comes back is numbers. The two talk through the
child's own input and output, which nobody else has. It never opens a camera: that is Stage's, and closes with Stage.

IT ENDS when the camera is switched off, when it has not answered for HANGS_S, and when Stage is gone, however that went: it watches Stage's process itself, on a thread of its own, so that
even a recognition that hangs does not stay behind."""
import os
import pickle
import struct
import subprocess
import sys
import threading
import time
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

LARGEST = 1920 * 1080 * 3
THREADS = 1                    # processor threads for each hand's network
START_S = 40.0                 # so long a slow computer may take to start it
HANGS_S = 8.0                  # seconds for one picture: then it is taken for dead (stage.livehands.desk looks every frame)
LOW = 0x00004000 | 0x08000000  # below normal priority, no window (Windows)


def _send(f, thing):
    data = pickle.dumps(thing, 5)
    f.write(struct.pack("<I", len(data)) + data)
    f.flush()


def _take(f):
    head = f.read(4)
    if len(head) < 4:
        raise EOFError("the hands' process has ended")
    n = struct.unpack("<I", head)[0]
    data = f.read(n)
    if len(data) < n:
        raise EOFError("the hands' process has ended")
    return pickle.loads(data)


def settings(c):
    return dict(smoothing=c["smoothing"], reach=c["reach"], references=c["references"])


class Apart:
    def __init__(self, path, threads=THREADS, low=True, engine=""):
        """engine: "opencv", or "" for the quicker one that is there."""
        self.shared = shared_memory.SharedMemory(create=True, size=LARGEST)
        self.parts = (0.0, 0.0)
        self.told, self.busy, self.pid, self.engine = None, None, None, ""      # busy: since when it works on a picture
        try:
            self.p = subprocess.Popen([sys.executable, "-m", "stage.livehands.apart", str(path), self.shared.name, str(int(threads)), engine or "any", str(os.getpid())], cwd=str(Path(__file__).resolve().parents[2]), stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=(LOW if low else 0x08000000) if sys.platform == "win32" else 0)
            late = threading.Timer(START_S, self.p.kill)               # one that never answers is ended, and that is said
            late.daemon = True
            late.start()
            try:
                said = _take(self.p.stdout)
            finally:
                late.cancel()
            if said[0] != "ready":
                raise (ImportError if said[0] == "ImportError" else RuntimeError)(said[1])
            self.engine, self.pid = "mediapipe" if said[1] == "Quick" else "opencv", said[2]
        except EOFError:
            self.close()
            raise RuntimeError("the hands' recognition could not be started") from None
        except BaseException:
            self.close()
            raise

    def look(self, bgr, t, c):
        f = 1
        while bgr[::f, ::f].size > LARGEST:
            f += 1
        bgr = bgr[::f, ::f]
        np.copyto(np.ndarray(bgr.shape, np.uint8, self.shared.buf), bgr)
        now = settings(c)
        self.busy = time.monotonic()
        _send(self.p.stdin, (bgr.shape, t, None if now == self.told else now))
        self.told = now
        got = _take(self.p.stdout)
        self.busy = None
        if isinstance(got, str):
            raise RuntimeError(got)
        got, self.parts = got[:-1], got[-1]                           # and how long it took over there, in ms: (all of it, finding the hands)
        return got

    def forget(self):
        pass

    def close(self):
        p = getattr(self, "p", None)
        if p is not None and p.poll() is None:
            p.kill()
        try:
            self.shared.close()
            self.shared.unlink()
        except (OSError, BufferError):
            pass


def _with(stage):
    """Ends this process when Stage's is gone."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.OpenProcess.restype, k.OpenProcess.argtypes = wintypes.HANDLE, [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        h = k.OpenProcess(0x00100000, False, stage)                    # only to wait for its end
        if h:
            k.WaitForSingleObject(h, 0xFFFFFFFF)
    else:
        while os.path.exists(f"/proc/{stage}") if os.path.isdir("/proc") else os.getppid() == stage:
            time.sleep(0.5)
    os._exit(0)


def main(argv=None):
    """The child. Its output belongs to the answers alone."""
    path, name, threads, engine, stage = sys.argv[1:] if argv is None else argv
    threading.Thread(target=_with, args=(int(stage),), name="stage-is-there", daemon=True).start()
    out, inp = sys.stdout.buffer, sys.stdin.buffer
    sys.stdout = sys.stderr
    try:
        import cv2
        cv2.setNumThreads(int(threads))
        from . import desk, model, track
        data = model.read(path)
        try:
            if engine == "opencv":
                raise ImportError
            tracker = track.Quick(path)
        except Exception:   # noqa: BLE001  not installed, or another version: OpenCV does it, slower
            tracker = track.Tracker(data, pair=True)
        people, reach = {s: desk._Person(s) for s in desk.SIDES}, 0.8
        shared = shared_memory.SharedMemory(name=name)
    except Exception as ex:   # noqa: BLE001
        _send(out, ("ImportError" if isinstance(ex, ImportError) else type(ex).__name__, str(ex)[:300]))
        return 1
    _send(out, ("ready", type(tracker).__name__, os.getpid()))
    while True:
        try:
            shape, t, now = _take(inp)
        except EOFError:
            return 0
        try:
            if now is not None:
                reach = now["reach"]
                desk.tune(people, now["smoothing"], now["references"])
            bgr = np.array(np.ndarray(shape, np.uint8, shared.buf))     # its own copy: the next picture may come while the palms are still searched for
            begin, tracker.took = time.perf_counter(), 0.0
            answer = desk.look(tracker, people, reach, bgr, t)
            _send(out, (*answer, ((time.perf_counter() - begin) * 1000, tracker.took)))
        except Exception as ex:   # noqa: BLE001  one bad picture
            _send(out, f"{type(ex).__name__}: {ex}"[:300])


if __name__ == "__main__":
    sys.exit(main())
