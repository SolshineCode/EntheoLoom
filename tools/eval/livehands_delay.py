"""Live hands: the whole way from a picture's arrival to the drawn hand, in the real Stage while it draws the neon hands.

    python tools/eval/livehands_delay.py [--seconds 40] [--model FILE] [--shot OUT.png]

A made-up camera gives made-up pictures of two hands, 30 a second, which open and close; everything else is the real program in a hidden window. Printed: readings a second, how old a
reading is when the drawing takes it, and how long after the first closed picture the drawn fingers have begun to move and have gone half the way.

Not in it: what the camera itself needs before it hands a picture over (30 to 100 ms for a webcam), one more frame until the projector shows it, and the projector's own delay."""
import argparse
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests" / "stage")]
HOLD = 1.2                     # seconds open, seconds closed


class Cap:
    """A camera whose pictures are made up. It says when it gave the first picture after each change."""

    def __init__(self, pictures, changes):
        self.pictures, self.changes, self.t0, self.n, self.was = pictures, changes, time.monotonic(), 0, 0

    def read(self):
        self.n += 1
        due = self.t0 + self.n / 30
        time.sleep(max(due - time.monotonic(), 0))
        now = time.monotonic()
        k = int((now - self.t0) / HOLD) % 2
        img = self.pictures[k][self.n % len(self.pictures[k])]
        if k != self.was:
            self.was = k
            self.changes.append((now, k))
        return True, img.copy()

    def release(self):
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--model")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--threads", type=int, help="processor threads for each hand's network")
    ap.add_argument("--readings", type=float, default=0, help="the most readings a second")
    ap.add_argument("--hands", type=int, default=2, choices=(1, 2))
    ap.add_argument("--normal", action="store_true", help="the recognition at normal priority")
    ap.add_argument("--inside", action="store_true", help="the recognition in Stage's own process, as it was until 2026-12-23, to compare")
    a = ap.parse_args(argv)
    import hand_pictures as P
    from stage import app, engine as E
    from stage.livehands import model
    from stage.livehands import apart, desk as D, track as T
    from stage.sources import camera
    D.READINGS = a.readings
    if a.normal:
        apart.Apart.__init__.__defaults__ = (apart.THREADS, False, "")
    if a.threads:
        apart.Apart.__init__.__defaults__ = (a.threads, True, "opencv")
    if a.inside:
        D.LiveHands._load = lambda self: T.Tracker(model.read(a.model or model.find()))
    if a.model:
        model.HERE = Path(a.model)
    pics = [[P.picture([(P.POSES[k], "right", P.PALM, (0.3, 0.85), 0.55), (P.POSES[k], "left", P.PALM, (0.7, 0.85), 0.55)][:a.hands], size=(640, 480), seed=i) for i in range(6)] for k in ("open", "fist")]
    changes, drawn, box = [], [], {}
    camera.cv2_opener = lambda *x: Cap(pics, changes)

    def never(*x, **k):
        raise RuntimeError("this measurement opens no real camera")
    import cv2
    cv2.VideoCapture = never
    real = E.Engine.attach_livehands

    def attach(self, desk):
        real(self, desk)
        box["engine"], box["desk"] = self, desk
        hands = self.mapping.room.sweeps.hands
        step = hands.frame

        def frame(*x, **k):
            step(*x, **k)
            drawn.append((time.monotonic(), *(float(o.x[3:15].mean()) for o in hands.each)))
        hands.frame = frame
    E.Engine.attach_livehands = attach

    def play():
        while "engine" not in box:
            time.sleep(0.1)
        e = box["engine"]
        time.sleep(2)
        e.submit(dict(cmd="surf", op="add"), source="panel")
        for p, v in (("room_on", 1), ("room_kind", 6), ("room_hands", 2), ("room_hand_life", 0.3)):
            e.submit(dict(cmd="set", path=f"comp/{p}", value=v), source="panel")
        time.sleep(8)
        box["on"] = time.monotonic()
        desk, steps = box["desk"], box.setdefault("steps", [])
        read, show = desk.read, desk.frame

        def reading(tracker, bgr, t):                                 # when a picture came, when work on it began and ended, and when a frame first used it
            begin = time.monotonic()
            read(tracker, bgr, t)
            steps.append([t, begin, time.monotonic(), None])
            box.setdefault("parts", []).append((*getattr(tracker, "parts", (0.0, 0.0)), (time.monotonic() - begin) * 1000))

        def shown(*x, **k):
            now, last = time.monotonic(), steps[-1] if steps else None
            if last is not None and last[3] is None:
                last[3] = now
            return show(*x, **k)
        desk.read, desk.frame = reading, shown
        e.submit(dict(cmd="livehands", on=True), source="panel")
        time.sleep(a.seconds)
        box["off"] = time.monotonic()
        box["engine_name"] = getattr(box["desk"]._tracker, "engine", "inside")
        box["packet"], box["fps"], box["errors"], box["work"] = e.live()["livehands"], e.live()["fps"], e.live()["errors"], box["desk"].work_ms
        box["turns"] = box["desk"].rate
        import _thread
        _thread.interrupt_main()
    threading.Thread(target=play, daemon=True).start()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        os.makedirs(os.path.join(d, "lib"))
        try:
            app.main(["--hidden", "--no-audio", "--no-midi", "--no-browser", "--port", "0", "--state", os.path.join(d, "state"), "--library", os.path.join(d, "lib"), "--size", a.size, "--program-size", a.size])
        except (KeyboardInterrupt, SystemExit):
            pass
    f = np.array(drawn)
    begun, half = [], []
    for (t, k), (end, _) in zip(changes[3:], changes[4:]):
        for h in (1, 2):
            part = f[(f[:, 0] >= t) & (f[:, 0] < end)]
            if len(part) < 10:
                continue
            before, after = part[0, h], np.median(part[-8:, h])
            if abs(after - before) < 0.15:
                continue
            way = (part[:, h] - before) / (after - before)
            begun.append((part[np.argmax(way > 0.1), 0] - t) * 1000)
            half.append((part[np.argmax(way > 0.5), 0] - t) * 1000)
    p = box.get("packet", {})
    row = lambda x: f"median {np.median(x):.0f} ms, 95 % under {np.percentile(x, 95):.0f} ms ({len(x)} movements)" if len(x) else "nothing measured"
    print(f"frames a second {box.get('fps')}; readings a second {p.get('readings_per_s')}; work on a picture {box.get('work', 0):.0f} ms; a reading is {p.get('delay_ms')} ms old when it is drawn (median)")
    many = lambda a_, b_: ((f[:, 0] >= a_) & (f[:, 0] < b_)).sum() / (b_ - a_)
    print(f"frames drawn a second: {many(box['on'] - 6, box['on']):.1f} before Live hands was on, {many(box['on'] + 6, box['off']):.1f} with it")
    st = np.array([x for x in box.get("steps", [])[10:] if x[3] is not None], float)
    if len(st):
        part = lambda a, b: f"{np.median((st[:, b] - st[:, a]) * 1000):.0f} / {np.percentile((st[:, b] - st[:, a]) * 1000, 95):.0f}"
        print(f"one picture, median / worst twentieth in ms ({len(st)}): waits until the last one is done {part(0, 1)}, worked on {part(1, 2)}, waits for the next frame {part(2, 3)}, in all {part(0, 3)}")
    if box.get("parts"):
        whole, find, trip = np.median(np.array(box["parts"][10:]), 0)
        print(f"work on a picture, medians: finding the hands {find:.0f} ms, pose and gestures {whole - find:.0f} ms, there and back and Stage's own part {trip - whole:.0f} ms")
    print("the drawn fingers begin to move after:", row(begun))
    print("the drawn fingers are half way after: ", row(half))
    print("engine:", box.get("engine_name"))
    print("status:", p.get("status"), "| hands:", {k: v.get("gesture") for k, v in (p.get("hands") or {}).items()}, "| errors:", box.get("errors"))


if __name__ == "__main__":
    main()
