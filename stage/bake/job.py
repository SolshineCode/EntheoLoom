"""Harvesting from inside Stage: one bake at a time, in a program of its own at low priority, so that the show's own drawing goes first.

It still shares the graphics card. So it does not start while a show performs, unless the person says `anyway`, and never in Lean Mode: a small tablet would take
hours; harvest on a larger computer and take the clips along (docs/LEAN_BAKE.md)."""
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

LINE = re.compile(r"^([a-z0-9-]+): (\d+) pictures")


class HarvestJob:
    def __init__(self, library_root, busy=lambda: "", lean=lambda: False, after=lambda: None, popen=subprocess.Popen, look=lambda: {}):
        self.library_root, self.busy, self.lean, self.after, self.popen, self.look = Path(library_root), busy, lean, after, popen, look
        self.lock, self.p = threading.Lock(), None
        self._s = dict(active=False, scene="", words="", made=[], failed=False)

    def state(self):
        with self.lock:
            return dict(self._s, made=list(self._s["made"]))

    def command(self, c):
        """A checked {"cmd": "bake", "op": ...}. ValueError with the reason when it cannot be done."""
        if c["op"] == "cancel":
            p = self.p
            if p is not None and p.poll() is None:
                p.terminate()
            return
        if c["op"] != "harvest":
            raise ValueError("here only harvest and cancel; the rest is `entheoloom bake` in a terminal")
        from .harvest import LOOK, SCENES, of_look
        if self.lean():
            raise ValueError("harvesting needs a stronger graphics card than this Lean Mode computer has: do it on another one and copy the clips")
        why = self.busy()
        if why and not c.get("anyway"):
            raise ValueError(f"not now: {why}. Harvesting shares the graphics card and could make the show stutter")
        look = self.look() if c["scene"] == LOOK else None
        title = (SCENES[c["scene"]] if look is None else of_look(look))["title"]
        with self.lock:
            if self._s["active"]:
                raise ValueError("a harvest is running already")
            self._s = dict(active=True, scene=c["scene"], words=f"Harvesting: {title}", made=[], failed=False)
        a = [sys.executable, "-u", "-m", "stage.bake", "scene", c["scene"], "--library", str(self.library_root), "--size", c["size"], "--bpm", str(c["bpm"])]
        if c.get("beats"):
            a += ["--beats", str(c["beats"])]
        if look is not None:
            a += ["--look", json.dumps(look)]
        threading.Thread(target=self._run, args=(a,), name="stage-harvest", daemon=True).start()

    def _run(self, a):
        last, code = "", 1
        try:
            flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self.p = self.popen(a, cwd=str(Path(__file__).resolve().parents[2]), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                env=dict(os.environ, PYTHONIOENCODING="utf-8"), creationflags=flags)
            for line in self.p.stdout:
                last = line.strip() or last
                m = LINE.match(line)
                if m:
                    with self.lock:
                        self._s["made"].append(m.group(1))
                    self.after()
            code = self.p.wait()
        except OSError as ex:
            last = str(ex)
        with self.lock:
            n = len(self._s["made"])
            self._s.update(active=False, failed=code != 0 and n == 0, words=f"{n} clip{'s' if n != 1 else ''} in the library" if code == 0 or n else f"It did not work: {last[:160]}")
        self.after()

    def close(self):
        p = self.p
        if p is not None and p.poll() is None:
            p.terminate()


def clean(c):
    """The fields of {"cmd": "bake", "op": "harvest"}."""
    from .harvest import LOOK, SCENES
    if c.get("scene") not in SCENES and c.get("scene") != LOOK:
        raise ValueError(f"no such scene; known: {LOOK} (the Room look as it is set now), {', '.join(SCENES)}")
    size, bpm, beats = c.get("size", "small"), c.get("bpm", 120), c.get("beats")
    if size not in ("small", "hd", "full"):
        raise ValueError("size must be small, hd or full")
    if isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not 60 <= bpm <= 200:
        raise ValueError("bpm must be 60 to 200")
    if beats is not None and beats not in (4, 8, 16, 32):
        raise ValueError("beats must be 4, 8, 16 or 32")
    return dict(scene=c["scene"], size=size, bpm=float(bpm), beats=beats, anyway=c.get("anyway") is True)


