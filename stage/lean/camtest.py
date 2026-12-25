"""The camera half of the speed test, only after a clear yes: what this computer's camera can do for mapping, and whether a small
stripe scan (stage.rig, the code the laptop uses) works here at all.

Lean Mode never opens a camera. This is not Lean Mode playing: it is a test of its own, in a process of its own, that a person
asked for, and the camera is closed when it ends. Pictures stay in memory and are gone with it, unless the person chose to
keep them. Only numbers are written down; a camera's name is not (it can hold a person's), only whether it says front or rear.

Every changing picture goes through stage.rig.light: slow fades, at most two changes a second."""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

SIZES = ((640, 360), (640, 480), (1280, 720), (1920, 1080))
SCAN_SIZE = (640, 360)
SCAN_WIDE = 800                 # a camera that only gives larger pictures is read at half size
LIMIT_S = 420.0


def facing(name):
    low = name.lower()
    for word, side in (("rear", "rear"), ("back", "rear"), ("front", "front"), ("user", "front"), ("world", "rear")):
        if word in low:
            return side
    return "unknown side"


def choose(names):
    """The camera to scan with: the rear one, else the first."""
    return next((i for i, n in enumerate(names) if facing(n) == "rear"), 0 if names else None)


def stop_box(on_stop):
    """A box on the tablet's own screen that ends the camera part at once: there may be no Esc key."""
    if sys.platform != "win32":
        return

    def show():
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, "The camera is on and the projector shows slowly changing stripes.\n\nTap OK to stop at once.",
                                         "EntheoLoom speed test: STOP", 0x30 | 0x40000)      # warning sign, always on top
        on_stop()
    threading.Thread(target=show, name="speed-test-stop", daemon=True).start()


def sizes(index, opener=None, now=time.perf_counter, seconds=2.0, guard=lambda: None):
    """For each size asked for: the size that came, and pictures a second."""
    if opener is None:
        from .cammap import opener                               # as the mapping scan opens it
    out = []
    for size in SIZES:
        guard()
        try:
            cap = opener(index, size, 30)
        except Exception:                                        # noqa: BLE001  drivers raise all sorts of things
            out.append(dict(asked=list(size), got=None, fps=None))
            continue
        try:
            shape, n, t0, end = None, 0, None, now() + seconds + 4.0
            while now() < end:
                ok, img = cap.read()
                if not ok or img is None:
                    time.sleep(0.01)
                    continue
                shape, n = [int(img.shape[1]), int(img.shape[0])], n + 1
                if n == 5:                                       # the first ones wait for the camera to wake up
                    t0 = now()
                if t0 is not None and now() - t0 >= seconds:
                    break
            fps = (n - 5) / (now() - t0) if t0 is not None and now() > t0 else None
            out.append(dict(asked=list(size), got=shape, fps=round(fps, 1) if fps else None))
        finally:
            cap.release()
    return out


class Half:
    """A camera whose pictures are averaged down to about SCAN_SIZE."""

    def __init__(self, camera):
        self.camera, self.name = camera, camera.name
        self.by = max(1, round(camera.size[0] / SCAN_SIZE[0])) if camera.size[0] > SCAN_WIDE else 1
        self.size = (camera.size[0] // self.by, camera.size[1] // self.by)

    def read(self):
        f = self.camera.read()
        k = self.by
        if k == 1:
            return f
        h, w = self.size[1] * k, self.size[0] * k
        small = f.img[:h, :w].reshape(self.size[1], k, self.size[0], k, *f.img.shape[2:]).mean(axis=(1, 3))
        return f._replace(img=np.rint(small).astype(np.uint8))

    def lock(self):
        return self.camera.lock()

    def exposure(self, step):
        return self.camera.exposure(step)

    def close(self):
        self.camera.close()


class Counted:
    """The display, counting pictures and noting when the last one stood still."""

    def __init__(self, display):
        self.display, self.pictures, self.at = display, 0, None

    def __getattr__(self, name):
        return getattr(self.display, name)

    def fade(self, picture, seconds):
        got = self.display.fade(picture, seconds)
        self.pictures, self.at = self.pictures + 1, time.perf_counter()
        return got


def measure(display, camera, clock, say, keep=None, guard=None):
    """Settings, delay, noise and one scan. `say` gets {what, ...numbers}. A Stop is told and ends it; nothing raises for a bad room."""
    from ..rig import find, lens, light as L, scan as SC
    from ..rig.capture import Shooter
    from ..rig.room import Stop, grey
    from . import machine
    display = Counted(display)
    cam = Shooter(L.Light(display, clock), camera, clock, average=2, guard=guard)
    try:
        say(dict(what="settings", size=list(camera.size), **camera.lock()))
        cam.light.black()
        cam.look(0.8)
        dark = np.stack([grey(camera.read().img) for _ in range(12)])
        say(dict(what="noise", levels=round(float(dark.std(axis=0).mean()), 2), black=round(float(dark.mean()), 1)))
        del dark
        say(dict(what="delay", seconds=round(cam.measure_delay(), 3), camera_fps=round(1 / cam.frame_s, 1)))
        _, trouble = cam.expose()
        before, first, t0 = machine.peak_mb() or 0.0, display.pictures, clock.now()
        r = SC.scan(cam)
        processing = time.perf_counter() - display.at                # from the last picture to the finished map
        n = display.pictures - first
        t = time.perf_counter()
        bent = lens.estimate(r)
        shapes = find.propose(r, bent["lens"])
        say(dict(what="scan", pictures=n, seconds=round(clock.now() - t0, 1), seconds_per_picture=round((clock.now() - t0) / max(n, 1), 2), processing_s=round(processing, 2),
                 shapes_s=round(time.perf_counter() - t, 2), shapes=len(shapes), trusted=round(r["trusted"], 3), lit=round(r["lit"], 3), discarded=r["discarded"],
                 sigma_px=SC.summary(r)["sigma_px"], peak_mb=round(machine.peak_mb() or 0.0), before_mb=round(before), camera=list(camera.size), projector=list(display.size),
                 why=list(r["why"]) + ([trouble] if trouble else [])))
        if keep is not None:
            SC.save(r, Path(keep))
    except Stop as ex:
        say(dict(what="stopped", why=ex.kind, words=str(ex)))
    except MemoryError:
        say(dict(what="stopped", why="memory", words="there was not enough memory for the scan"))


def tap_window(glfw):
    """A small window on the tablet's own screen while the projector shows stripes. Returns its count of taps."""
    count = dict(taps=0)
    main = glfw.get_primary_monitor()
    x, y = glfw.get_monitor_pos(main)
    glfw.default_window_hints()
    glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)
    glfw.window_hint(glfw.FOCUSED, False)
    glfw.window_hint(glfw.AUTO_ICONIFY, False)
    win = glfw.create_window(520, 260, "Tap or click in here a few times while the stripes run", None, None)
    if not win:
        return None
    glfw.set_window_pos(win, x + 80, y + 120)
    count["keep"] = lambda _w, _b, action, _m: count.update(taps=count["taps"] + 1) if action == glfw.PRESS else None
    glfw.set_mouse_button_callback(win, count["keep"])
    return count


def main(argv=None):
    """`python -m stage.lean.camtest CONFIG.json`: started by stage.lean.speedtest after a yes, not by hand."""
    with open((sys.argv[1:] if argv is None else argv)[0], encoding="utf-8") as f:
        c = json.load(f)
    out = open(c["out"], "a", encoding="utf-8", buffering=1)

    def say(row):
        out.write(json.dumps(dict(row, kind="camera")) + "\n")
    try:
        import cv2
        say(dict(what="opencv", version=cv2.__version__))
    except Exception as ex:                                      # noqa: BLE001
        say(dict(what="opencv", version=None, words=type(ex).__name__))
        return 1
    from ..rig import devices as D
    from ..rig.room import Clock, Stop
    from . import orphan
    from .cammap import opener
    from .speedstages import _esc_down
    asked = threading.Event()
    orphan.watch(asked.set, c["tmp"])
    camera = display = None
    t0 = time.monotonic()

    def guard():
        if _esc_down():
            raise Stop("asked", "Esc was pressed")
        if asked.is_set():
            raise Stop("asked", "it was stopped by hand")
        if time.monotonic() - t0 > LIMIT_S:
            raise Stop("time", "the camera part took too long")
    try:
        stop_box(asked.set)
        say(dict(what="sizes", camera=c["side"], list=sizes(c["index"], guard=guard)))
        clock = Clock()
        display = D.ProjectorWindow(None, clock)                 # Stop with words when there is no second screen
        taps = tap_window(display.glfw)
        display.glfw.make_context_current(display.win)
        camera = Half(D.WebCamera(c["index"], "camera", SCAN_SIZE, clock=clock, opener=opener))
        measure(display, camera, clock, say, c.get("keep"), guard)
        say(dict(what="touch", taps=taps["taps"] if taps else None, projector_alive=display.alive()))
    except Stop as ex:
        say(dict(what="stopped", why=ex.kind, words=str(ex)))
    except Exception as ex:                                      # noqa: BLE001  whatever a driver does, the numbers so far count
        say(dict(what="stopped", why="error", words=type(ex).__name__))
    finally:
        for x in (camera, display):
            if x is not None:
                try:
                    x.close()
                except Exception:                                # noqa: BLE001
                    pass
        out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
