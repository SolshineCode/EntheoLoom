"""The illusions in the show (stage.mapping.illusions, sanctuary): what they need of the measured room and of the map, prepared beside the show, and their numbers from the Room look's controls.

    <state>/space.npz     the room as one distance a projector pixel (stage.rig.space, put there by `entheoloom rig space --use`): shape, how each spot gives light back, flat walls, and the seat:
                          where the scan was made from that saw the most. Private, like every scan.
    Source                Place for the newest file and map; never waits. The work is done in a program of its own that gives way to the show:
                          python -m stage.mapping.illusion_room FOLDER
    Pictures              draws `shadows` (of light), `sanctuary` and `lamps`, one for a window's context"""
import math
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TIME_LIMIT = 300.0
LOOKS = dict(shadows=19, sanctuary=20, lamps=21)      # the surface shader's numbers; their room_kind is 8, 9 and 10


class Place(NamedTuple):
    space: object              # illusions.Space
    window: object             # sanctuary.Window, or None: no cloth is mapped
    seat: tuple                # where one watches from, in the form's lengths
    far: float                 # the back wall's distance in those lengths, for places given in distances to it


def outlines(sset, size):
    """({role: [rings, ...]}) of what is mapped, in the pixels the room was measured in."""
    from .nearfield import outline
    from .wall_looks import is_cloth
    k = np.array([size[0] / sset.output[0], size[1] / sset.output[1]])
    out = {}
    for s in sset.enabled():
        rings = [np.asarray(r, float) * k for r in outline(sset, s) if len(r) >= 3]
        if rings:
            out.setdefault("cloth" if is_cloth(s) else s.get("role", "auto"), []).append(rings)
    return out


def _signed(things, size, far=64):
    import cv2
    w, h = size
    whole = np.zeros((h, w), np.uint8)
    for rings in things:
        one = np.zeros((h, w), np.uint8)
        cv2.fillPoly(one, [np.round(r * 16).astype(np.int32) for r in rings], 255, cv2.LINE_8, 4)
        whole = np.maximum(whole, one)
    return np.clip(cv2.distanceTransform(whole, cv2.DIST_L2, 5) - cv2.distanceTransform(255 - whole, cv2.DIST_L2, 5), -far, far).astype(np.float32)


def prepare(path, sset_like):
    """Place from the file and what is mapped (`outlines`' dictionary). ValueError or OSError when the file is not one of ours."""
    from . import forms as M, illusions as I, sanctuary as S, ways
    f = M.load(path)
    with np.load(path, allow_pickle=False) as d:
        if "seat" not in d or "light" not in d:
            raise ValueError("this is a form, not a room: make it with `entheoloom rig space`")
        light, seat = d["light"].astype(np.float32) / 255, tuple(float(x) for x in d["seat"])
        walls = [(w[:3].astype(float), w[3:].astype(float)) for w in d["walls"]]
    things, cloth = sset_like.get("object", []), sset_like.get("cloth", [])
    green = I.plants(things, light, f.size) if things else []
    rim = _signed(things, f.size) if things else None
    leaves = ways.build(f.size, [(i, "thing", [list(map(tuple, r)) for r in rings]) for i, (rings, _) in enumerate(green)]) if green else None
    sp = I.space(f, light, walls=walls, noisy=True, rim=rim, leaves=None if leaves is None else leaves[::-1], plant=np.any([m for _, m in green], axis=0) if green else np.zeros(f.data.shape[:2], bool))
    win = None
    if cloth:
        edge = _signed(cloth, f.size)
        try:
            win = S.window(f, np.where(rim > 1.5, -1, edge) if rim is not None else edge, whole=edge)._replace(rim=edge)
        except ValueError:
            pass
    far = float(np.median([abs(np.asarray(n) @ np.asarray(at)) for n, at in walls])) if walls else 1.0
    return Place(sp, win, seat, far)


class Source:
    def __init__(self, threaded=True):
        self.threaded, self.lock = threaded, threading.Lock()
        self.key, self.place, self._next, self._busy, self.error = None, None, None, False, ""
        self._closed, self._path, self._look, self._stamp = False, None, 0.0, None

    def close(self):
        """No more work: what runs is ended."""
        with self.lock:
            self._closed, self._next = True, None

    def get(self, path, sset):
        now = time.monotonic()
        if path is not self._path or now >= self._look:                             # a virus scanner can make this question last longer than a frame
            self._path, self._look = path, now + 1.0
            try:
                self._stamp = path.stat().st_mtime_ns if path is not None else None
            except OSError:
                self._stamp = None
        stamp = self._stamp
        if stamp is None:
            self.key, self.place, self.error = None, None, "no room was measured for it: entheoloom rig space, with --use"
            return None
        key = (str(path), stamp, id(sset), sset.rev, tuple(sset.output))
        if key != self.key:
            self.key = key
            with self.lock:
                self._next = (path, key, sset)
                start, self._busy = not self._busy, True
            if start and self.threaded:
                threading.Thread(target=self._work, name="illusions", daemon=True).start()
            elif start:
                self._work()
        with self.lock:
            return self.place

    def says(self, kinds):
        """For the panel, about the looks that are wanted now: "working", why they cannot be shown, or "" when all is well."""
        with self.lock:
            busy, place, error = self._busy, self.place, self.error
        if error:
            return (error.partition(": ")[2] or error) if error.split(":")[0].endswith("Error") else error
        if place is None:
            return "working" if busy else ""
        return "nothing in the map is a cloth: choose Cloth under In the room for the surface it shall open in" if "sanctuary" in kinds and place.window is None else ""

    def _work(self):
        while True:
            if self.threaded:
                time.sleep(0.4)                                                     # while a corner is dragged the map changes sixty times a second
            with self.lock:
                job, self._next = self._next, None
                if job is None or self._closed:
                    self._busy = False
                    return
            p, why = None, ""
            try:
                shapes = outlines(job[2], _size(job[0]))
                p = apart(job[0], shapes, lambda: self._closed or self._next is not None) if self.threaded else prepare(job[0], shapes)
                if p is None:
                    continue                                                        # another state is wanted already
            except ImportError:
                why = "this needs the package opencv-python"
            except Exception as ex:                                                 # noqa: BLE001  a broken file or map: the films go on, and the panel says why
                why = str(ex)[:200] if isinstance(ex, Refused) else f"{type(ex).__name__}: {ex}"[:200]
            with self.lock:
                if self._next is None:
                    self.place, self.error = (p if p is not None else self.place if not why else None), why


class Refused(Exception):
    """What the program said is wrong with the file or the map, in its own words."""


def apart(path, shapes, stop):
    """`prepare` in a program of its own, below everything else: it takes seconds, and Python's lock would hold the show up. None when `stop()` says that nobody wants it any more.
    Nothing of the room stays on the disk. Where such a program does not start or dies, it is done here."""
    with tempfile.TemporaryDirectory(prefix="stage_room_", ignore_cleanup_errors=True) as folder:
        a, b = Path(folder) / "in", Path(folder) / "out"
        a.write_bytes(pickle.dumps((str(path), shapes), 5))
        flags = dict(creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt" else {}
        p, end = None, time.monotonic() + TIME_LIMIT
        try:
            p = subprocess.Popen([sys.executable, "-m", "stage.mapping.illusion_room", folder], cwd=str(ROOT), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"), **flags)
            while p.poll() is None and time.monotonic() < end:
                if stop():
                    return None
                time.sleep(0.1)
            if p.poll() == 0:
                got, said = pickle.loads(b.read_bytes())                            # written a moment ago by our own program, in a folder only this one knows
                if said:
                    raise Refused(said)
                return got
        except OSError:
            pass
        finally:
            if p is not None:
                if p.poll() is None:
                    p.kill()
                    p.wait(10)
                p.stdin.close()
    return prepare(path, shapes)


def main(folder):
    from .depthsource import _ends_with_its_stage
    _ends_with_its_stage()
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass                                                                        # said by whatever needs it
    path, shapes = pickle.loads((Path(folder) / "in").read_bytes())
    try:
        out = (prepare(Path(path), shapes), "")
    except ImportError:
        out = (None, "this needs the package opencv-python")
    except Exception as ex:                                                         # noqa: BLE001
        out = (None, f"{type(ex).__name__}: {ex}"[:200])
    (Path(folder) / "out").write_bytes(pickle.dumps(out, 5))


def _size(path):
    with np.load(path, allow_pickle=False) as d:
        return tuple(int(v) for v in d["size"])


def eye(v, place):
    """Where one watches from: the seat the scan knows; with `room_seen` up to 1 the place set in the Room look (to the projector's right, above it, towards the wall, in distances to it)."""
    k = min(max(v["room_seen"], 0.0), 1.0)
    chosen = np.array([v["room_vx"], -v["room_vy"], v["room_vz"]]) * place.far
    return np.array(place.seat) * (1 - k) + chosen * k


class Pictures:
    def __init__(self, ctx, threaded=True):
        self.ctx, self.source, self.lamps, self.hall = ctx, Source(threaded), None, None

    def release(self):
        self.source.close()
        for o in (self.lamps, self.hall):
            if o is not None:
                o.release()
        self.lamps = self.hall = None

    def draw(self, kind, place, size, v, t, beat, calm=False):
        """The look's light as a texture for the whole output, or None: nothing to draw it on. v: the Room look's values."""
        from . import illusions as I, sanctuary as S
        power = 0.7 * min(max(v["room_strength"], 0.0), 2.0)
        level, bass = min(max(beat["level"], 0.0), 1.0), min(max(beat["bass"], 0.0), 1.0)
        if kind in ("shadows", "lamps"):
            if self.lamps is None:
                self.lamps = I.Illusions(self.ctx)
            s = (I.turned if kind == "shadows" else I.settings)(place.space, t, strength=power, level=level, bass=bass, hue=v["room_hue"], calm=calm)
            second = min(v["room_light2"] / 0.4, 2.0)
            s["power"] = (s["power"][0], s["power"][1] * second)
            s["power_"] = (s["power_"][0], s["power_"][1] * second)                 # its bulb with it
            return self.lamps.draw(place.space, size, s)
        if place.window is None:
            return None
        if self.hall is None:
            self.hall = S.Sanctuary(self.ctx)
        s = S.settings(place.window, eye(v, place), t, strength=power, level=level, bass=bass, calm=calm, sway=2.0 * v["room_sway"])
        s["plants"] = v["room_plants"]
        return self.hall.draw(place.space, place.window, size, s)


if __name__ == "__main__":
    from stage.mapping import illusion_room as _own      # so that what is handed over belongs to the module Stage knows, not to "__main__"
    _own.main(sys.argv[1])
    os._exit(0)
