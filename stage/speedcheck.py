"""Does the owner's own map hold 60 pictures a second? A second Stage is started without a window, with a copy of the map and of what was measured of the room, and measured in four parts:
the map alone, with fairies, with the drawn hands, with four layers of moving pictures. The running show and its files are not touched; nothing is drawn on the projector. It uses the
graphics card, though: not while a show is playing.

    run(state_dir)        dict(state, words, parts: [dict(name, title, state, words, fps, slow_ms, late)])

Without a window the picture is not waited for by a display, so this says what the computer can do; a second program, heat or an empty battery can make it slower on the night."""
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

WANT = 60.0
GOOD, FAIR = 0.96, 0.80        # shares of it
SECONDS, SETTLE_S = 20.0, 4.0
COPIED = ("mapping", "room", "form")      # files of the state folder that begin so
OFF = {"comp/room_on": 0.0, "comp/fairy_on": 0.0}
LAYERS = ("plasma_nebula", "twirl_tunnel", "starfield", "noise")      # pictures that move and take some work
SLOWED = 0.7                   # of its usual clock
HELP = dict(map="Use a smaller program size", fairies="Use fewer fairies", hands="Play the drawn hands without other looks", layers="Use fewer layers")


def _set(**values):
    return [dict(cmd="set", path="comp/" + k, value=float(v)) for k, v in values.items()]


def _layers():
    from .effects import GENERATORS
    use = [g for g in LAYERS if g in GENERATORS] + [g for g in GENERATORS if g not in LAYERS]
    return [dict(cmd="slot_from_generator", deck=0, layer=i, column=0, generator=g) for i, g in enumerate(use[:4])] + [dict(cmd="launch_cell", deck=0, layer=i, column=0) for i in range(4)]


PARTS = (("map", "The map alone", lambda: []), ("fairies", "With fairies", lambda: _set(fairy_on=1, fairy_count=7)), ("hands", "With the drawn hands", lambda: _set(room_on=1, room_kind=6)),
         ("layers", "With four layers", _layers))


def copied(state_dir, to):
    """The map and the room, nothing else: no shows, no settings, no keys."""
    to = Path(to)
    to.mkdir(parents=True, exist_ok=True)
    for p in Path(state_dir).iterdir() if state_dir and Path(state_dir).is_dir() else ():
        if p.is_file() and p.name.startswith(COPIED):
            shutil.copy2(p, to / p.name)


class Hidden:
    """A Stage without a window, asked through its own panel address on this computer."""
    def __init__(self, state_dir, size="1920x1080"):
        self.dir = Path(tempfile.mkdtemp(prefix="entheoloom_speed_"))
        copied(state_dir, self.dir / "state")
        (self.dir / "library").mkdir()
        self.out = []
        self.proc = subprocess.Popen([sys.executable, "-u", "-m", "stage", "--library", str(self.dir / "library"), "--state", str(self.dir / "state"), "--port", "0", "--hidden", "--no-midi", "--no-qr",
                                      "--no-browser", "--no-audio", "--lights", "off", "--spout-out", "off", "--link", "off", "--session-log", "off", "--size", size], cwd=Path(__file__).resolve().parents[1],
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._read, daemon=True).start()
        t, m = time.time(), None
        while not m:
            m = re.search(r"http://127\.0\.0\.1:(\d+)/\S*k=([\w-]+)", "".join(self.out))
            if not m and (self.proc.poll() is not None or time.time() - t > 90):
                self.close()
                raise ValueError("the hidden Stage did not start: " + "".join(self.out)[-300:].strip())
            time.sleep(0.2)
        self.port, self.key = m.groups()

    def _read(self):
        for line in self.proc.stdout:
            self.out.append(line)

    def ask(self, path, data=None):
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=None if data is None else json.dumps(data).encode(), headers={"X-Token": self.key, "Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=10) as f:
            return json.loads(f.read())

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        shutil.rmtree(self.dir, ignore_errors=True)


def measure(stage, seconds=SECONDS, wait=time.sleep, say=lambda text: None):
    parts, clock = [], []
    for name, title, do in PARTS:
        say(f"{title}: about {seconds:.0f} seconds")
        stage.ask("/api/cmd", [dict(cmd="set", path=p, value=v) for p, v in OFF.items()] + do())
        wait(SETTLE_S)
        if name == "layers":
            for _ in range(10):                                            # they begin on the beat
                on = len((stage.ask("/api/live").get("transport") or {}).get("playing") or {})
                if on >= 4:
                    break
                wait(1.0)
            else:
                parts.append(dict(name=name, title=title, state="none", words=f"{title}: not measured, only {on} of 4 began to play.", fps=0.0, slow_ms=0.0, late=0))
                continue
        late, got = (stage.ask("/api/live").get("health") or {}).get("late_frames", 0), []
        for _ in range(max(1, round(seconds))):
            wait(1.0)
            got.append(stage.ask("/api/live").get("health") or {})
        clock += [float(h["cpu_speed"]) for h in got if isinstance(h.get("cpu_speed"), (int, float))]
        fps = sorted(float(h.get("fps") or 0.0) for h in got)
        low = fps[len(fps) // 10]                                          # a slow second in ten counts, a single one does not
        slow = max(float(h.get("frame_ms_p95") or 0.0) for h in got)
        state = "good" if low >= GOOD * WANT else "look" if low >= FAIR * WANT else "stop"
        words = {"good": f"holds {WANT:.0f} pictures a second", "look": f"falls to {low:.0f} pictures a second at times: movement may stutter a little",
                 "stop": f"only {low:.0f} pictures a second: it stutters"}[state]
        parts.append(dict(name=name, title=title, state=state, words=f"{title}: {words}.", fps=round(low, 1), slow_ms=round(slow, 1), late=int(got[-1].get("late_frames", 0)) - int(late)))
    stage.ask("/api/cmd", [dict(cmd="set", path=p, value=v) for p, v in OFF.items()])
    bad = [p for p in parts if p["state"] in ("look", "stop")]
    missed = [p for p in parts if p["state"] == "none"]
    slowed = sorted(clock)[len(clock) // 2] if clock else None
    note = f" The processor runs at only {slowed:.0%} of its speed now (hot, or saving power): this says little about a cool laptop on mains power. Let it cool and check again." if slowed is not None and slowed < SLOWED else ""
    worst = min(bad, key=lambda p: p["fps"]) if bad else None
    return dict(state="stop" if any(p["state"] == "stop" for p in bad) else "look" if bad or missed else "good", parts=parts,
                words=(f"Your map holds {WANT:.0f} pictures a second in all four parts." if not bad and not missed else missed[0]["words"] if not bad else
                f"{worst['words']} {HELP[worst['name']]}, close other programs, and plug the laptop in.") + note)


def run(state_dir, seconds=SECONDS, start=Hidden, wait=time.sleep, say=lambda text: None):
    stage = start(state_dir)
    try:
        return measure(stage, seconds, wait, say)
    finally:
        stage.close()
