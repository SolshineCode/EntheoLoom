"""Try a projector and a webcam on a real wall, or on a simulated one.

    python -m stage.rig check                          a minute: is everything ready? Says what to fix, saves one photo
    python -m stage.rig run --until 06:30              scan and try mappings until then, unattended, then black
    python -m stage.rig status                         what was done, what is best, what nobody has looked at yet
    python -m stage.rig review 7 keep "what you saw"   the word that makes a result count
    python -m stage.rig add flatten --set cols=10 --set rows=6 --why "..."     queue another experiment, also while it runs
    python -m stage.rig stop                           end the run soon, black
    python -m stage.rig devices                        list displays and cameras; opens neither

Add --sim uneven (or flat, ledge) to do any of it in a simulated room: no projector, no camera.
The same commands work as `entheoloom rig ...`.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import night as N
from . import session as SE
from .capture import Shooter
from .light import Light
from .room import Clock, Stop

WARNING = """The projector will show slowly changing black and white stripes for a while (at most two changes a second, always
faded). Do not go on if anyone who is sensitive to flashing light or to stripes can see it. The webcam takes pictures of
whatever is in front of it; they stay in the session folder on this computer. No sound is recorded."""


def parser():
    p = argparse.ArgumentParser(prog="rig", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="do", required=True)

    def common(q, devices=True):
        q.add_argument("--session", help="folder of the session (default: a new one for check, the latest for the rest, under your user folder)")
        if devices:
            q.add_argument("--display", help="the projector: number or part of its name (see: devices)")
            q.add_argument("--camera", help="the webcam: number or part of its name")
            q.add_argument("--camera-size", default="1280x720")
            q.add_argument("--sim", choices=("flat", "uneven", "ledge"), help="a simulated room instead of real devices")
            q.add_argument("--sim-small", action="store_true", help="a small simulated room, for quick tests")
            q.add_argument("--sim-event", action="append", default=[], help="KIND:FROM:TO in seconds: person, lamp, knock, camera_gone, display_gone")
            q.add_argument("--yes", action="store_true", help="the warning about changing patterns was read")
        return q
    common(sub.add_parser("check", help="is everything ready?"))
    r = common(sub.add_parser("run", help="scan and try mappings until a fixed time"))
    r.add_argument("--until", help="HH:MM, the next one")
    r.add_argument("--hours", type=float)
    r.add_argument("--picture", help="a still picture to show through each mapping as well")
    r.add_argument("--exit-when-done", action="store_true", help="do not wait for more experiments")
    r.add_argument("--worker", type=float, help=argparse.SUPPRESS)
    for name, words in (("status", "what was done and what is best"), ("stop", "end the run soon")):
        common(sub.add_parser(name, help=words), False)
    a = common(sub.add_parser("add", help="queue an experiment"), False)
    a.add_argument("kind", choices=sorted(N.KINDS))
    a.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    a.add_argument("--why", default="")
    v = common(sub.add_parser("review", help="say what you saw in a run's photos"), False)
    v.add_argument("number", type=int)
    v.add_argument("verdict", choices=("keep", "reject"))
    v.add_argument("seen")
    v.add_argument("--next", default="", help="what to change next")
    v.add_argument("--by", default="")
    sub.add_parser("devices", help="list displays and cameras")
    b = sub.add_parser("black", help=argparse.SUPPRESS)
    b.add_argument("--display")
    b.add_argument("--off")
    return p


def open_session(args, new=False):
    home = SE.default_home()
    if args.session:
        return SE.Session(SE.outside_any_repo(args.session))
    if new:
        return SE.Session.new(home)
    f = SE.newest(home)
    if f is None:
        raise ValueError("there is no session yet: run `check` first")
    return SE.Session(f)


def devices(args):
    """(display, camera, clock, draw): the real ones, or a simulated room's."""
    if args.sim:
        from . import sim
        kw = dict(projector=(640, 400), camera=(640, 360)) if args.sim_small else {}
        ev = [dict(zip(("kind", "from", "to"), (k, float(a), float(b)))) for k, a, b in (e.split(":") for e in args.sim_event)]
        room = sim.Room(args.sim, events=ev, **kw)
        return room.display, room.camera, room.clock, _draw(None)
    from . import devices as D
    clock = Clock()
    w, h = (int(v) for v in args.camera_size.lower().split("x"))
    if args.camera is not None and str(args.camera).isdigit():
        index, name = int(args.camera), f"camera {args.camera}"
    else:
        index, name = D.choose_camera(D.camera_names(), args.camera)
    display = D.ProjectorWindow(args.display, clock)
    try:
        camera = D.WebCamera(index, name, (w, h), clock=clock)
    except BaseException:
        display.close()
        raise
    return display, camera, clock, _draw(display.ctx)


def _draw(ctx):
    from .stage_picture import StagePicture
    try:
        return StagePicture(ctx)
    except Exception:                                            # noqa: BLE001  no graphics: the simulator has a plain way
        if ctx is not None:
            raise
        from .sim import draw_flat_card
        return draw_flat_card


def agree(args):
    if args.sim or args.yes:
        return True
    print(WARNING)
    try:
        return bool(sys.stdin) and sys.stdin.isatty() and input("Type yes to go on: ").strip().lower() == "yes" or _not_agreed()
    except EOFError:                                             # Windows calls an empty input a keyboard
        return _not_agreed()


def _not_agreed():
    print("\nNot started. Type yes, or add --yes once the person in charge has agreed.")
    return False


def do_check(args):
    from . import check as C
    if not agree(args):
        return 2
    s = open_session(args, new=True)
    display, camera, clock, _ = devices(args)
    try:
        folder = s.numbered("check")
        cam = Shooter(Light(display, clock), camera, clock)
        rep = C.check(cam, folder, SE.code_version())
    finally:
        camera.close()
        display.close()
    s.log(f"check: {rep.worst()}")
    words = dict(ok="READY.", warn="READY, but see the warnings above.", fail="NOT READY: fix what failed above, then check again.")[rep.worst()]
    print(f"\n{words}\nPhoto and numbers: {folder / 'check.jpg'}\nSession: {s.folder}")
    return 1 if rep.worst() == "fail" else 0


def _seconds(args):
    if (args.until is None) == (args.hours is None):
        raise ValueError("say when to stop: --until 06:30 or --hours 6")
    s = N.seconds_until(args.until) if args.until else args.hours * 3600.0
    if not 0 < s <= N.MAX_HOURS * 3600:
        raise ValueError(f"a run lasts at most {N.MAX_HOURS:.0f} hours")
    return s


def do_run(args):
    if args.worker is not None:
        return worker(args)
    if not agree(args):
        return 2
    seconds = _seconds(args)
    s = open_session(args)
    stop = s.folder / "STOP"
    if stop.exists():
        stop.rename(s.folder / f"STOP.old-{int(time.time())}")
    if not s.waiting() and not s.runs():
        N.first_plan(s)
    s.log(f"run for {seconds / 3600:.1f} hours, {len(s.waiting())} experiments waiting")
    end, black = time.time() + seconds, None
    if not args.sim:
        from .devices import choose_screen, screens
        import glfw
        glfw.init()
        try:
            screen = choose_screen(screens(glfw), args.display)      # before anything opens: is there a projector at all?
        finally:
            glfw.terminate()
        off = s.folder / "black.off"
        off.unlink(missing_ok=True)
        black = subprocess.Popen([sys.executable, "-m", "stage.rig", "black", "--display", str(screen.index), "--off", str(off)], cwd=SE.ROOT)
        time.sleep(2.0)
    from stage.awake import keep_awake
    sleep_again = keep_awake()
    keep = [a for a in sys.argv[1:] if a not in ("--yes",)] if args.argv is None else list(args.argv)

    def start():
        cmd = [sys.executable, "-u", "-m", "stage.rig", *keep, "--yes", "--worker", str(end - time.time())]
        if "--session" not in keep:
            cmd += ["--session", str(s.folder)]
        with open(s.folder / "worker.txt", "ab") as out:
            return subprocess.Popen(cmd, cwd=SE.ROOT, stdout=out, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED="1"))
    print(f"Running until {time.strftime('%H:%M', time.localtime(end))}. Session: {s.folder}\nTo stop early: rig stop (or Ctrl+C here).")
    try:
        code = N.supervise(s, start, seconds)
    except KeyboardInterrupt:
        stop.write_text("Ctrl+C", encoding="utf-8")
        code = N.EXIT_STOP
        time.sleep(4.0)
    finally:
        sleep_again()
    print(N.table(s))
    if black is not None and black.poll() is None:
        print("\nThe projector stays black. Press Esc in its window, or switch it off.")
    return 0 if code in (N.EXIT_OK, N.EXIT_STOP) else 1


def worker(args):
    s = open_session(args)
    s.state(doing="opening the projector and the camera")
    try:
        display, camera, clock, draw = devices(args)
    except Stop as ex:
        s.log(f"stopped: {ex}")
        s.state(doing="stopped", why=ex.kind, words=str(ex))
        return N.EXIT_STOP
    try:
        light = Light(display, clock)
        kit = N.Kit(light, camera, clock, Shooter(light, camera, clock), draw, SE.code_version(), _still(args.picture))
        guard = N.Guard(s, clock, clock.now() + args.worker, display, temperature=(lambda: None) if args.sim else N.gpu_temperature)
        ex = N.work(s, kit, guard, stay=not (args.exit_when_done or args.sim))
    finally:
        camera.close()
        display.close()
    return N.EXIT_OK if ex.kind in ("done", "time", "asked") else N.EXIT_STOP


def _still(path):
    if not path:
        return None
    import numpy as np
    from PIL import Image
    return np.array(Image.open(path).convert("RGB").resize((1280, 720)))


def do_black(args):
    """A black window on the projector until Esc, or until the file --off appears."""
    from . import devices as D
    w = D.ProjectorWindow(args.display)
    w.glfw.set_window_attrib(w.win, w.glfw.FLOATING, False)          # the worker's window lies over it
    off = Path(args.off) if args.off else None
    while not w.glfw.window_should_close(w.win) and w.glfw.get_key(w.win, w.glfw.KEY_ESCAPE) != w.glfw.PRESS and not (off and off.exists()):
        w._draw(1.0)
        time.sleep(0.1)
    w.glfw.terminate()
    return 0


def do_devices(args):
    import glfw

    from . import devices as D
    glfw.init()
    try:
        for x in D.screens(glfw):
            print(f"display {x.index}: {x.name}, {x.w} x {x.h} at {x.refresh:.0f} Hz, own resolution {x.native[0]} x {x.native[1]}" + ("  (main screen)" if (x.x, x.y) == (0, 0) else ""))
    finally:
        glfw.terminate()
    for i, n in enumerate(D.camera_names()):
        print(f"camera {i}: {n}")
    return 0


def _value(text):
    try:
        return json.loads(text)
    except ValueError:
        return text


def main(argv=None):
    args = parser().parse_args(argv)
    args.argv = argv
    try:
        if args.do == "check":
            return do_check(args)
        if args.do == "run":
            return do_run(args)
        if args.do == "devices":
            return do_devices(args)
        if args.do == "black":
            return do_black(args)
        s = open_session(args)
        if args.do == "status":
            print(N.table(s))
        elif args.do == "stop":
            (s.folder / "STOP").write_text("asked", encoding="utf-8")
            print("It stops after the picture it is taking.")
        elif args.do == "add":
            bad = [x for x in args.set if "=" not in x]
            if bad:
                raise ValueError(f"--set takes NAME=VALUE, not '{bad[0]}'")
            print(f"queued as {s.add(args.kind, {k: _value(v) for k, v in (x.split('=', 1) for x in args.set)}, args.why):04d}")
        elif args.do == "review":
            s.review(args.number, args.verdict, args.seen, args.next, args.by)
            print(N.table(s).splitlines()[-1])
        return 0
    except (Stop, ValueError) as ex:
        print(f"Cannot do that: {ex}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
