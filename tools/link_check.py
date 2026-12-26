"""How far apart are the beats? Stage's engine and a second program (another process with the same library) in one real
Ableton Link session on this computer. Needs LinkPython-extern. No window, no sound.

    python tools/link_check.py [seconds of steady measuring, default 130]

It joins the network for that time: other people's Link programs on the same network would see two more peers and share the
tempo changes, so do not run it during somebody's show. Beats are compared at the same moment of Link's own clock, which both
processes read from the same timer, so the numbers hold for the two sessions and not for screens or loudspeakers.
"""
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FRAME = 1 / 60


def peer(bpm):
    """The second program: answers one JSON line per question."""
    from link import Link
    link = Link(bpm)
    link.enabled = True
    clock = link.clock()
    for line in sys.stdin:
        q = json.loads(line)
        s = link.captureAppSessionState()
        if "tempo" in q:
            s.setTempo(q["tempo"], clock.micros())
            link.commitAppSessionState(s)
        if "play" in q:
            link.startStopSyncEnabled = True
            s.setIsPlaying(q["play"], clock.micros())
            link.commitAppSessionState(s)
        at = int(q.get("at") or clock.micros())
        print(json.dumps(dict(beat=s.beatAtTime(at, 4), bpm=s.tempo(), peers=link.numPeers(), at=at)), flush=True)
    link.enabled = False


class Peer:
    def __init__(self, bpm):
        self.p = subprocess.Popen([sys.executable, "-u", __file__, "--peer", str(bpm)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.ask()

    def ask(self, **q):
        self.p.stdin.write(json.dumps(q) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def close(self):
        self.p.stdin.close()
        self.p.wait(10)


class Show:
    """Stage's engine at 60 frames a second. Every frame: how far its beat is from the peer's, and did it leap?"""

    def __init__(self, folder):
        from stage.engine import Engine
        self.e = Engine(Path(folder) / "lib", Path(folder) / "state")
        self.e.link.start()
        self.leap, self.slow, self.last = 0.0, 0.0, None

    def cmd(self, **c):
        self.e.submit(c, source="panel")

    def run(self, seconds, peer=None, until=None, leaps=True):
        """[(seconds since the start, ms apart, the peer's bpm)]; ends early when until(row) is true."""
        rows, t0, nxt = [], time.perf_counter(), time.perf_counter()
        while (now := time.perf_counter()) - t0 < seconds:
            self.e.frame(FRAME)
            took = time.perf_counter() - now
            st = self.e.clock.state()
            at = self.e.clock._link_at
            if self.last is not None and leaps and at and self.last[1]:
                plain = (at - self.last[1]) / 6e7 * max(st.bpm, self.last[2])
                self.leap = max(self.leap, st.beat - self.last[0] - 1.25 * plain, self.last[0] - st.beat)
            self.last = (st.beat, at, st.bpm)
            self.slow = max(self.slow, took)
            if peer is not None and at:
                a = peer.ask(at=at)
                d = (st.beat - a["beat"] + 2) % 4 - 2
                rows.append((now - t0, d * 60000 / a["bpm"], a["bpm"], st.bpm))
                if until is not None and until(rows[-1]):
                    break
            nxt = max(nxt + FRAME, time.perf_counter())
            time.sleep(max(0.0, nxt - time.perf_counter()))
        return rows


def words(rows):
    v = sorted(abs(r[1]) for r in rows)
    return f"median {statistics.median(v):.4f} ms, 99 % under {v[int(len(v) * 0.99)]:.4f} ms, worst {v[-1]:.4f} ms ({len(v)} frames)"


def locked(row):
    return abs(row[1]) < 1.0 and abs(row[2] - row[3]) < 0.01


def main(steady):
    with tempfile.TemporaryDirectory() as folder:
        s = Show(folder)
        s.cmd(cmd="bpm", value=126)
        s.run(1.3)
        s.cmd(cmd="link", enabled=True)
        s.run(5)
        print("alone:", s.e.live()["link"]["text"])
        p = Peer(120.0)
        r = s.run(20, p, until=lambda row: p.ask()["peers"] and locked(row))
        print(f"the other program joins late: it has Stage's tempo ({r[-1][2]:.2f}) and is in time after {r[-1][0]:.2f} s")
        s.run(1, p)
        print("     ", s.e.live()["link"]["text"])
        print(f"steady, {steady:g} s:", words(s.run(steady, p)))
        for who, bpm in (("Stage", 140.0), ("the other", 100.0), ("Stage", 174.0), ("the other", 126.0)):
            s.cmd(cmd="bpm", value=bpm) if who == "Stage" else p.ask(tempo=bpm)
            r = s.run(5, p, until=lambda row: abs(row[2] - bpm) < 0.01 and locked(row))
            all_ = r + s.run(5, p)
            print(f"{who} sets {bpm:g}: both have it after {r[-1][0] * 1000:.0f} ms; from the change on: {words(all_)}")
        a = p.ask()
        s.cmd(cmd="resync")
        s.run(0.5, p, leaps=False)
        s.last = None
        b = p.ask()
        drift = (b["beat"] - a["beat"] - (b["at"] - a["at"]) / 6e7 * a["bpm"]) * 60000 / a["bpm"]
        print(f"RESYNC in Stage moves the other program's beat by {drift:.4f} ms; afterwards {words(s.run(5, p))}")
        a = p.ask()
        s.cmd(cmd="link", op="bar1")
        s.run(1, p, leaps=False)
        s.last = None
        b = p.ask()
        drift = b["beat"] - a["beat"] - (b["at"] - a["at"]) / 6e7 * a["bpm"]
        print(f"'bar 1 for everybody' moves it by {drift:.2f} beats; afterwards {words(s.run(3, p))}")
        s.cmd(cmd="link", start_stop=True)
        s.run(0.5, p)
        p.ask(play=True)
        s.run(2, p)
        p.ask(play=False)
        s.run(1, p)
        held = s.e.clock.paused
        p.ask(play=True)
        r = s.run(10, p, until=lambda row: s.last is not None and locked(row))
        print(f"their stop holds Stage's beat: {held}; their start lets it go and it is in time after {r[-1][0]:.2f} s")
        p.p.kill()                                         # as when a computer drops off the network: no goodbye
        t = time.perf_counter()
        while s.e.live()["link"]["peers"] and time.perf_counter() - t < 30:
            s.run(0.1)
        print(f"the other program is killed: noticed after {time.perf_counter() - t:.1f} s;", s.e.live()["link"]["notice"]["text"])
        s.cmd(cmd="link", enabled=False)
        s.run(1)
        p = Peer(133.0)
        time.sleep(4)
        s.cmd(cmd="link", enabled=True)
        r = s.run(20, p, until=lambda row: abs(row[2] - 133) < 0.01 and locked(row))
        print(f"Stage joins late: it has the other's tempo ({r[-1][3]:.2f}) and is in time after {r[-1][0]:.2f} s; then {words(s.run(10, p))}")
        p.close()
        s.e.close()
        print(f"largest leap of Stage's beat in all of this (RESYNC left out): {max(0.0, s.leap):.5f} beats; longest engine frame {s.slow * 1000:.1f} ms")


if __name__ == "__main__":
    if "--peer" in sys.argv:
        peer(float(sys.argv[-1]))
    else:
        main(float(sys.argv[1]) if len(sys.argv) > 1 else 130.0)
