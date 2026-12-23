"""`rig run`: work through the experiments until a fixed time, unattended.

Two processes. The WORKER has the projector window and the camera and does the experiments. The SUPERVISOR holds nothing: it
starts the worker, starts it again after a crash (the experiment begins afresh, the finished ones stay), ends it when it hangs
or the time is up, and keeps the computer awake meanwhile. Before any of that it opens a plain BLACK window on the projector
that outlives both, so that whatever happens the wall is dark and not a bright desktop.

The worker stops, black, when: the time is up; a file STOP lies in the session folder; the projector's display or the camera
is gone; the disk is nearly full; the graphics card stays too hot. It waits, showing a still picture, while something moves in
front of the camera, and throws the spoiled photos away."""
import shutil
import subprocess
import sys
import time

import numpy as np

from . import fit
from . import light as L
from . import metrics as M
from . import scan as SC
from . import session as SE
from .capture import Shooter
from .room import Stop

DISK_MIN_GB = 5.0
HOT_C, COOL_C, HOT_WAIT_S = 86, 76, 1200.0
MAX_HOURS = 14.0
HANG_S = 240.0                 # no sign of life for this long: the worker hangs
MAX_CRASHES = 6
TRIES = 2                      # an experiment that crashed this often is left out
EXIT_OK, EXIT_STOP = 0, 3

DOTS = (15, 9, 0.5)            # columns, rows, place in the cell: the pattern the best is chosen by
HELD_OUT = (11, 7, 0.37)       # another pattern, only ever reported: if it disagrees, the choice was luck


class Kit:
    """What an experiment works with."""

    def __init__(self, light, camera, clock, shooter, draw, version, picture=None):
        self.light, self.camera, self.clock, self.shooter, self.draw = light, camera, clock, shooter, draw
        self.version, self.picture = version, picture


def gpu_temperature():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return float(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class Guard:
    """Called between photos: raises Stop when the night must end, waits while the graphics card cools, shows it is alive."""

    def __init__(self, session, clock, until, display, temperature=gpu_temperature, free_gb=None):
        self.session, self.clock, self.until, self.display, self.temperature = session, clock, until, display, temperature
        self.free_gb = free_gb or (lambda: shutil.disk_usage(session.folder).free / 1e9)
        self.doing, self._slow, self._beat = "starting", -1e9, -1e9

    def __call__(self):
        now = self.clock.now()
        if now >= self.until:
            raise Stop("time", "the time is up")
        if (self.session.folder / "STOP").exists():
            raise Stop("asked", "a STOP file was put into the session folder")
        if now - self._beat > 5.0:
            self._beat = now
            self.session.state(doing=self.doing, left_s=round(self.until - now))
        if now - self._slow < 20.0:
            return
        self._slow = now
        if not self.display.alive():
            raise Stop("display", "the projector's display is gone, or its window was closed")
        if self.free_gb() < DISK_MIN_GB:
            raise Stop("disk", f"less than {DISK_MIN_GB:.0f} GB are free on the disk")
        t = self.temperature()
        if t is not None and t >= HOT_C:
            self._cool(t)

    def _cool(self, t):
        self.session.log(f"the graphics card is at {t:.0f} C: waiting for it to cool")
        t0 = self.clock.now()
        while t is not None and t > COOL_C:
            if self.clock.now() - t0 > HOT_WAIT_S or self.clock.now() >= self.until:
                raise Stop("hot", f"the graphics card stays at {t:.0f} C")
            self.session.state(doing="cooling", left_s=round(self.until - self.clock.now()))
            self.display.hold(1.0)
            self.clock.sleep(14.0)
            t = self.temperature()


# ---------------------------------------------------------------------------------------------- the experiments

def do_scan(kit, session, params, folder):
    before = session.last("scan")
    r = SC.scan(kit.shooter, average=params.get("average"), linear=params.get("linear", True))
    SC.save(r, folder)
    out = SC.summary(r)
    if before is not None:
        old = SC.load(before["folder"])
        if old["px"].shape == r["px"].shape and old["size"] == r["size"]:
            out.update(M.repeat(old, r), against=before["number"])
    return out


def do_flatten(kit, session, params, folder):
    """Fit a warp to a scan, project test patterns through it, photograph and measure them."""
    import cv2
    runs = [r for r in session.runs() if r["kind"] == "scan" and "failed" not in r["metrics"]]
    want = params.get("scan")
    use = next((r for r in runs if r["number"] == want), None) if want else (runs[-1] if runs else None)
    if use is None:
        raise ValueError(f"no finished scan {want or ''}".strip())
    scan = SC.load(use["folder"])
    from . import lens as LN
    guess = LN.estimate(scan) if params.get("lens", True) else dict(lens=LN.straight(scan["ok"].shape[::-1]), words="The webcam's lens bend is left as it is.")
    lens = guess["lens"]                                          # from here on, places are those of the straightened view
    rect = params.get("rect") or fit.rectangle(fit.straightened(scan["ok"], lens), params.get("aspect", 16 / 9))
    surf, rep = fit.grid(scan, rect, params.get("cols", 8), params.get("rows", 8), params.get("curve", "smooth"), params.get("smooth", 0.02), lens=lens)
    SE.write_json(folder / "warp.json", dict(size=list(scan["size"]), surface=surf))
    store, cam, prog = fit.store_of(surf, tuple(kit.light.size)), kit.shooter, (1280, 720)

    def shot(name, picture, colour=False):
        img = kit.draw(store, picture, tuple(kit.light.size))
        p = cam.photo(img, params.get("average"), colour)
        out = np.clip(np.rint(p), 0, 255).astype(np.uint8)
        if name:
            cv2.imwrite(str(folder / name), out if out.ndim == 2 else out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        return p
    dark = cam.photo(L.flat(kit.light.size, 0), params.get("average"))
    out = dict(rep, scan=use["number"], lens=dict(bend=round(lens.bend, 4), corner_px=round(lens.at_corner(), 1), words=guess["words"]))
    for name, (cols, rows, shift) in (("", DOTS), ("held_", HELD_OUT)):
        pic, at = L.dots(prog, cols, rows, shift)
        got, places = M.dots(shot(f"{name or 'test_'}dots.jpg", pic), dark, at, cols, rows, rect, lens)
        out.update({name + k: v for k, v in got.items()})
        if not name:
            np.save(folder / "dots.npy", places)
    out.update(M.lit_area(shot("white.jpg", np.full((prog[1], prog[0]), 255, np.uint8)), dark, scan["white"], rect, lens=lens))
    shot("grid.jpg", grid_card(prog))
    if kit.picture is not None:
        shot("picture.jpg", kit.picture, colour=True)
    if out["placed"] and out["held_placed"] and out["held_placed"] > 1.5 * out["placed"] + 0.1:
        out["doubt"] = "the pattern that was not used for choosing is much worse: do not trust this number"
    cam.light.black()
    return out


def grid_card(size):
    """Thin lines, a circle and a frame: what a person judges straightness by."""
    import cv2
    w, h = size
    img = np.zeros((h, w), np.uint8)
    for k in range(17):
        cv2.line(img, (round(k * (w - 1) / 16), 0), (round(k * (w - 1) / 16), h), 200, 3)
    for k in range(10):
        cv2.line(img, (0, round(k * (h - 1) / 9)), (w, round(k * (h - 1) / 9)), 200, 3)
    cv2.circle(img, (w // 2, h // 2), int(0.4 * h), 255, 4)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), 255, 8)
    return img


KINDS = dict(scan=do_scan, flatten=do_flatten)


def first_plan(session):
    """What a night starts with when nothing else was asked for."""
    session.add("scan", {}, "the first map of the wall")
    session.add("scan", {}, "the same again: how far apart two scans are is the measuring noise")
    session.add("flatten", dict(cols=1, rows=1), "what four corners alone can do: everything else must beat this")
    for c, r in ((4, 4), (8, 8), (12, 12), (16, 9)):
        session.add("flatten", dict(cols=c, rows=r), f"a {c} x {r} grid")
    session.add("scan", dict(average=8), "twice the photos: does it lower the noise?")
    session.add("flatten", dict(cols=8, rows=8), "8 x 8 on the calmer scan")
    session.add("scan", {}, "has anything drifted since the start?")


# ---------------------------------------------------------------------------------------------- the worker

def work(session, kit, guard, stay=True, log=print):
    """Do the waiting experiments until Stop. With `stay` it waits for new ones when none are left. Returns the Stop."""
    def say(words):
        session.log(words)
        log(words)
    kit.shooter.guard, kit.shooter.log = guard, say
    try:
        guard()
        kit.camera.lock()
        kit.shooter.measure_delay()
        _, trouble = kit.shooter.expose()
        say(f"ready: camera delay {kit.shooter.delay * 1000:.0f} ms" + (f"; {trouble}" if trouble else ""))
        while True:
            guard()
            todo = [(n, e) for n, e in session.waiting()]
            if not todo:
                if not stay:
                    raise Stop("done", "every experiment is done")
                guard.doing = "waiting for experiments"
                kit.light.black()
                kit.light.display.hold(5.0)
                continue
            one(session, kit, guard, *todo[0], say)
    except Stop as ex:
        say(f"stopped: {ex}")
        if ex.kind != "display":
            try:
                kit.light.black()
            except Stop:
                pass
        session.state(doing="stopped", why=ex.kind, words=str(ex))
        return ex


def one(session, kit, guard, n, e, say):
    name = f"{n:04d} {e['kind']} {e.get('params') or ''}".strip()
    crashed = session.crashes(n) + any(p.name.startswith(f"{n:04d}-") and ".crashed-" not in p.name for p in (session.folder / "runs").iterdir())
    folder = session.begin(n, e, kit.version)
    if crashed >= TRIES:
        say(f"{name}: left out, it crashed the program {crashed} times")
        session.finish(folder, dict(failed="it crashed the program", crashes=crashed))
        return
    guard.doing = name
    say(f"{name}: begins. {e.get('why', '')}".strip())
    t0, thrown = kit.clock.now(), kit.shooter.discarded
    try:
        if e["kind"] not in KINDS:
            raise ValueError(f"no experiment is called '{e['kind']}'; there are {', '.join(KINDS)}")
        for again in range(3):
            try:
                m = KINDS[e["kind"]](kit, session, dict(e.get("params") or {}), folder)
                break
            except Stop as ex:
                if ex.kind != "relit" or again == 2:
                    raise
                say(f"{name}: {ex}. Once more from the start")
    except (ValueError, TypeError, KeyError) as ex:              # this experiment cannot be done; the night goes on
        m = dict(failed=f"{type(ex).__name__}: {ex}"[:300])
    except Stop as ex:
        if ex.kind not in ("unusable", "moving", "relit"):
            shutil.rmtree(folder, ignore_errors=True)              # cut short by the end of the night: not a crash, and nothing measured
            raise
        m = dict(failed=str(ex))
    m.update(took_s=round(kit.clock.now() - t0, 1), thrown_away=kit.shooter.discarded - thrown)
    session.finish(folder, m)
    say(f"{name}: " + (f"failed: {m['failed']}" if "failed" in m else tell(e["kind"], m)))


def tell(kind, m):
    if kind == "scan":
        s = f"{m['trusted']:.1%} of the lit picture measured, noise {m['sigma_px']} px, {m['seconds']:.0f} s"
        return s + (f", {m['repeat_median']} px from scan {m['against']}" if m.get("repeat_median") is not None else "") + ("; " + "; ".join(m["why"]) if m["why"] else "")
    if m.get("placed") is None:
        return f"only {m['found']} of {m['of']} test dots were found"
    return (f"dots {m['placed']} px off (worst {m['placed_worst']}), rows and columns straight to {m['straight']}, evenly spaced to {m['even']}; "
            f"held-out pattern {m['held_placed']}; edges {m['edge']}, spill {m['spill']:.1%}" + (f". {m['doubt']}" if "doubt" in m else ""))


# ---------------------------------------------------------------------------------------------- the supervisor

def supervise(session, start, seconds, clock=time, log=print, hang_s=HANG_S, pause_s=15.0, poll_s=2.0):
    """`start()` -> a Popen of the worker. Returns the exit code to give the person."""
    end, crashes = clock.time() + seconds, 0

    def say(words):
        session.log(words)
        log(words)
    while True:
        p = start()
        began = clock.time()
        while p.poll() is None:
            clock.sleep(poll_s)
            beat = (SE.read_json(session.folder / "state.json") or {}).get("beat", 0)
            if clock.time() > end + 90:
                say("the time is up and the worker did not stop by itself: ending it")
                _kill(p)
                return EXIT_STOP
            if clock.time() - max(beat, began) > hang_s:
                say(f"no sign of life for {hang_s:.0f} s: ending the worker")
                _kill(p)
        if p.returncode in (EXIT_OK, EXIT_STOP):
            return p.returncode
        crashes += 1
        say(f"the worker crashed (code {p.returncode}), {crashes} of at most {MAX_CRASHES}")
        if crashes >= MAX_CRASHES:
            say("too many crashes: giving up. The wall stays black")
            session.state(doing="stopped", why="crashes", words="too many crashes")
            return EXIT_STOP
        if clock.time() + pause_s >= end or (session.folder / "STOP").exists():
            return EXIT_STOP
        clock.sleep(pause_s)


def _kill(p):
    p.kill()
    try:
        p.wait(15)
    except subprocess.TimeoutExpired:
        pass


def seconds_until(text, now=None):
    """Seconds from now until the next HH:MM on the clock."""
    try:
        h, m = (int(v) for v in text.split(":"))
        if not (0 <= h < 24 and 0 <= m < 60):
            raise ValueError
    except ValueError:
        raise ValueError(f"'{text}' is not a time like 06:30") from None
    t = time.localtime(now)
    s = (h * 3600 + m * 60) - (t.tm_hour * 3600 + t.tm_min * 60 + t.tm_sec)
    return s if s > 0 else s + 86400


def table(session):
    """The session in words, for `rig status`."""
    runs, top = session.runs(), session.best()
    out = [f"{session.folder}"]
    st = SE.read_json(session.folder / "state.json")
    if st:
        out.append(f"now: {st.get('doing')}" + (f" ({st['words']})" if st.get("words") else "") + f", {st['at']}")
    for r in runs:
        mark = "BEST" if top and r["number"] == top["number"] else ""
        rv = r["review"]
        out.append(f"{r['number']:04d} {r['kind']:8} {str(r['params'] or ''):34} " + (f"failed: {r['metrics']['failed']}" if "failed" in r["metrics"] else tell(r["kind"], r["metrics"]))
                   + (f"  [{rv['verdict']}: {rv['seen']}]" if rv else "") + (f"  <- {mark}" if mark else ""))
    out.append(f"waiting: {len(session.waiting())}")
    if top is None:
        out.append("no usable mapping yet")
    elif SE.seen(top):
        out.append(f"best: {top['number']:04d}, looked at and kept")
    else:
        out.append(f"best by the numbers: {top['number']:04d}. NOBODY HAS LOOKED AT IT: open its photos, then `rig review {top['number']} keep|reject \"what you saw\"`")
    return "\n".join(out)


if __name__ == "__main__":
    sys.exit("use: python -m stage.rig")
