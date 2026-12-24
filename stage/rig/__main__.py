"""Try a projector and a webcam on a real wall, or on a simulated one.

    python -m stage.rig check                          a minute: is everything ready? Says what to fix, saves one photo
    python -m stage.rig run --until 06:30              scan and try mappings until then, unattended, then black
    python -m stage.rig status                         what was done, what is best, what nobody has looked at yet
    python -m stage.rig review 7 keep "what you saw"   the word that makes a result count
    python -m stage.rig add flatten --set cols=10 --set rows=6 --why "..."     queue another experiment, also while it runs
    python -m stage.rig stop                           end the run soon, black
    python -m stage.rig devices                        list displays and cameras; opens neither
    python -m stage.rig pattern                        a still pattern to photograph with a phone from anywhere (Esc ends it)
    python -m stage.rig photo a.jpg b.jpg              read such photos: do they fit the scan, and what do they add?

    python -m stage.rig merge RUN RUN... --out m.json  scans from several camera positions as one map of the room
    python -m stage.rig room RUN RUN... --out FOLDER   the same scans as a room in 3D: lenses, walls, points, and how far to trust them
    python -m stage.rig show m.json                    put such a map on the wall, photograph it and check it

    python -m stage.rig form --use STATE               a tree trunk, a bush, rocks: two quick scans, and their true form for Stage's looks. Also outdoors
    python -m stage.rig form SCAN SCAN --only 1        the same from scans that were made already, only piece 1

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
            q.add_argument("--sim", choices=("flat", "uneven", "ledge", "yard"), help="a simulated room instead of real devices")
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
    k = sub.add_parser("pattern", help="show the still pattern for photos from other places, until Esc")
    k.add_argument("--display", help="the projector: number or part of its name (see: devices)")
    k.add_argument("--fine", action="store_true", help="smaller squares, for thin things; needs a sharp photo from close by")
    k.add_argument("--off", help=argparse.SUPPRESS)
    o = common(sub.add_parser("photo", help="read photos of the still pattern"), False)
    o.add_argument("file", nargs="+")
    o.add_argument("--size", help="the projector's resolution, like 1920x1080 (default: as in the session's latest scan)")
    g = sub.add_parser("merge", help="one map from scans taken from several camera positions")
    g.add_argument("scan", nargs="+", help="folders of finished scans, the NEWEST FIRST: things are put where it has them, and its camera decides what looks upright")
    g.add_argument("--out", required=True, help="the map file to write (.json); a picture of it is put beside it")
    r = sub.add_parser("room", help="the room in 3D from scans made at two or more places, the projector not moved in between")
    r.add_argument("scan", nargs="+", help="folders of finished scans")
    r.add_argument("--out", required=True, help="a new folder for the model; it shows the room, so it stays private like the scans")
    r.add_argument("--not-square", action="store_true", help="never take walls to be at right angles, even when they nearly are")
    r.add_argument("--use", metavar="STATE", nargs="?", const="stage_state", help="also give the measured walls to Stage (its state folder; default stage_state), for the living wall")
    r.add_argument("--export", action="store_true", help="also write room.glb and room_blender.py, for films made from the projector's place")
    r.add_argument("--seen", type=_three, metavar="RIGHT,UP,FRONT", help="with --export: also a script for a film seen from there (as Room look, Seen from says it)")
    r.add_argument("--tape", action="append", default=[], metavar="X1,Y1,X2,Y2,METRES",
                   help="a distance measured in the room between the places two projector pixels light; the first gives metres, more are only compared")
    q = sub.add_parser("space", help="the whole room as one depth picture, for the illusions (shadows that wander, a sanctuary behind the cloth), from two or more scans, the projector not moved in between")
    q.add_argument("scan", nargs="+", help="folders of finished scans")
    q.add_argument("--lens", metavar="ROOM.JSON", help="lenses measured before (room.json of `rig room`)")
    q.add_argument("--seat", type=int, metavar="N", help="the place you watch from stood where scan N was made (1 the first); default: the one that saw the most")
    q.add_argument("--map", metavar="MAPPING.JSON", help="a saved map: the outlines of its things make leaves and stems exact (default: mapping.json of the --use folder, if there is one)")
    q.add_argument("--out", help="folder for space.npz (default: beside the first scan)")
    q.add_argument("--use", metavar="STATE", nargs="?", const="stage_state", help="also give it to Stage (its state folder; default stage_state). A running Stage shows it at once")
    f = common(sub.add_parser("form", help="the true form of a trunk, a bush, rocks, for the looks lamp, waves and crystals; indoors or out"))
    f.add_argument("scan", nargs="*", help="folders of finished scans; none: scan now")
    f.add_argument("--places", type=int, default=2, choices=(1, 2, 3, 4), help="from how many places the webcam looks (default 2; 1 needs --lens)")
    f.add_argument("--lens", metavar="ROOM.JSON", help="the lenses of an earlier measurement with the same projector and webcam: then one scan is enough")
    f.add_argument("--only", metavar="1,3", help="use only these pieces (their numbers are in form.png)")
    f.add_argument("--gap", type=float, default=0.02, help="how wide the gaps between leaves are that get light too, in parts of the picture's width (default 0.02; 0: none, 0.05: a thin bush becomes one shape)")
    f.add_argument("--walls", action="store_true", help="keep flat walls and the ground too")
    f.add_argument("--out", help="folder for form.npz and form.png (default: a new one in the session)")
    f.add_argument("--use", metavar="STATE", nargs="?", const="stage_state", help="also give the form to Stage (its state folder; default stage_state). A running Stage shows it at once")
    f.add_argument("--quick", action="store_true", help="the scan for a wind: it never waits for things to keep still, and is less exact. Used by itself when the careful one cannot be finished")
    f.add_argument("--anyway", action="store_true", help="give Stage the form even when the scan is judged to be bad")
    f.add_argument("--keep-photos", action="store_true", help="with --quick: also keep every photo of the scan (photos.npz, 20 to 40 MB), to look into a scan that went wrong")
    f.add_argument("--wait", type=float, metavar="SECONDS", help="time to carry the webcam to its next place, instead of pressing Enter")
    w = common(sub.add_parser("show", help="put a map on the wall, photograph it and check it"))
    w.add_argument("map")
    w.add_argument("--against", help="folder of a scan from where the camera stands now (default: the session's latest)")
    w.add_argument("--hold", type=float, default=15.0, help="seconds the coloured map stays on the wall")
    c = common(sub.add_parser("picture", help="is the picture visible, sharp, and still where it was at a scan? Three still, dim pictures, about 12 seconds"))
    c.add_argument("--base", action="append", default=[], metavar="SCAN", help="folder of a scan to compare with; more than one may be given")
    c.add_argument("--photos", metavar="FILE", help="look at photos kept with --save instead of using the projector and the webcam")
    c.add_argument("--save", metavar="FILE", help="keep the three photos (.npz). They show the room: never into a repository. Without this nothing is kept")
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
        if args.sim == "yard":
            from .sim_yard import Yard
            room = Yard(events=ev, **(dict(projector=(960, 540), camera=(640, 360)) if args.sim_small else {}))
        else:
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
        latest = time.strftime("%H:%M", time.localtime(time.time() + N.MAX_HOURS * 3600 - 60))
        raise ValueError(f"a run lasts at most {N.MAX_HOURS:.0f} hours, and {f'until {args.until} it is' if args.until else 'that is'} {s / 3600:.1f}. "
                         f"The latest time you can give now is {latest}: --until {latest}")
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


def do_pattern(args):
    """The still pattern on the projector, faded in, until Esc or until the file --off appears."""
    from . import devices as D, markers as MK
    w = D.ProjectorWindow(args.display)
    off = Path(args.off) if args.off else None
    try:
        light = Light(w, w.clock)
        light.show(MK.pattern(w.size, "small" if args.fine else "large"))
        print("The pattern is on the projector. Photograph it from any other place, without flash. Esc in its window ends it.")
        while not w.glfw.window_should_close(w.win) and w.glfw.get_key(w.win, w.glfw.KEY_ESCAPE) != w.glfw.PRESS and not (off and off.exists()):
            w._draw(1.0)
            time.sleep(0.05)
    finally:
        w.close()
    return 0


def do_photo(args):
    """Read photos of the pattern beside the session's latest scan. Kept: the picture's pixels (nothing the phone wrote) and its map."""
    from . import markers as MK, photos as PH, scan as SC, views as V
    s = open_session(args, new=args.session is None and SE.newest(SE.default_home()) is None)
    scans = sorted(p.parent for p in s.folder.glob("runs/*/decode.npz"))
    scan = SC.load(scans[-1]) if scans else None
    size = tuple(int(v) for v in args.size.lower().split("x")) if args.size else scan["size"] if scan else None
    if size is None or len(size) != 2:
        raise ValueError("there is no scan in this session: say the projector's resolution, like --size 1920x1080")
    views, bad = [scan] if scan is not None and tuple(scan["size"]) == size else [], 0
    names = [f"the scan {scans[-1].name}"] if views else []
    print("\n".join(names + [V.coverage(views)["words"]]) if views else "No scan at this resolution to compare with.")
    for f in args.file:
        try:
            img = PH.load(Path(f).read_bytes())
            got = MK.read(img, size)
        except (OSError, ValueError) as ex:
            print(f"{Path(f).name}: {ex}")
            bad += 1
            continue
        v = MK.view(got, img)
        checks = [V.compare(o, v) for o in views]
        print(f"{Path(f).name}: {len(got.ids)} of {got.layout.count} squares, {got.dropped} thrown out.")
        for n, c in zip(names, checks):
            print(f"  beside {n}: {c['words']}")
        if any(c["verdict"] == "other" for c in checks):
            print("  Not used.")
            bad += 1
            continue
        folder = s.numbered("photo")
        PH.keep(v["photo"], folder / "photo.jpg")
        import numpy as np
        np.savez_compressed(folder / "decode.npz", px=v["px"], py=v["py"], ok=v["ok"], size=np.array(size, np.int32))
        views.append(v)
        names.append(f"photo {folder.name}")
    if views:
        print("All together: " + V.coverage(views)["words"])
    return 1 if bad else 0


def _with_unseen(img, gone):
    """Hatched in red."""
    import numpy as np
    img = img.copy()
    y, x = np.indices(gone.shape)
    lines = ((x + y) // 4) % 2 == 0
    img[gone & lines] = (255, 40, 40)
    return img


def _three(text):
    try:
        v = tuple(float(x) for x in text.split(","))
    except ValueError:
        v = ()
    if len(v) != 3:
        raise argparse.ArgumentTypeError("three numbers, like 0.05,0.39,-0.1")
    return v


def use_room(model, state):
    """Only what Stage needs of a room model: lenses, walls and axes. Not the points, not the webcam's places."""
    d = json.loads((model / "room.json").read_text(encoding="utf-8"))
    state.mkdir(parents=True, exist_ok=True)
    (state / "room3d.json").write_text(json.dumps({k: d[k] for k in ("version", "id", "projector", "parts", "axes")}, indent=1), encoding="utf-8")


def do_room(args):
    from . import roomfit as F, scan as SC
    out, tape = Path(args.out), []
    if (out / "room.json").exists():
        raise ValueError(f"there is a room model in {out} already: choose another folder")
    for text in args.tape:
        try:
            x1, y1, x2, y2, m = (float(v) for v in text.split(","))
        except ValueError:
            raise ValueError(f"--tape takes X1,Y1,X2,Y2,METRES, not '{text}'") from None
        tape.append(((x1, y1), (x2, y2), m))
    folders = [Path(f) for f in args.scan]
    views = [SC.with_photo(SC.load(f), f) for f in folders]
    try:
        m = F.measure(views, square=not args.not_square, tape=tape, say=lambda s: print("... " + s, flush=True))
    except F.TooLittle as ex:
        print(f"No room model: {ex}")
        return 1
    d = F.save(m, out)
    m["id"] = d["id"]
    if args.export:
        from . import roomout as O
        O.export(m, out, args.seen)
    print("\n".join(m["words"]))
    if args.use:
        use_room(out, Path(args.use))
        print(f"Stage uses these walls now ({args.use}).")
    if args.export:
        print("room.glb and room_blender.py show your room to whoever gets them. Films made with them fit only while nothing is moved.")
    print(f"{len(m['cloud']['X'])} points, {len(m['parts'])} flat parts. Model {d['id']} in {out}")
    return 0


def _carry(args, light, clock, k):
    """Time to put the webcam somewhere else. The projector shows a quiet grey meanwhile, to see by."""
    from .light import flat
    light.show(flat(light.size, 70))
    where = "a good step to the OTHER side of the projector" if k == 1 else "to another place again, higher or lower"
    print(f"\nNOW CARRY THE WEBCAM {where}, still pointing at the same thing. Do not touch the projector.", flush=True)
    if args.sim:
        light.display.room.stand(k % 2)
        return
    if args.wait is None and sys.stdin and sys.stdin.isatty():
        import threading
        done = threading.Event()
        threading.Thread(target=lambda: (input("When it stands firmly, press Enter: "), done.set()), daemon=True).start()
        while not done.is_set():
            light.display.hold(0.1)
    else:
        s = 25.0 if args.wait is None else args.wait
        print(f"The next scan begins in {s:.0f} seconds.", flush=True)
        light.display.hold(s)
    light.display.hold(1.0)                                            # hands off


def _scan_places(args, s):
    """[(folder, scan)], one from each place: careful scans, or quick ones when asked for or when things do not keep still."""
    from . import quick as Q, scan as SC
    display, camera, clock, _ = devices(args)
    got = []
    try:
        light, say, quick = Light(display, clock), lambda m: print("... " + m, flush=True), args.quick
        cam = Q.Steady(light, camera, clock, average=3, log=say) if quick else Q.Careful(light, camera, clock, log=say)
        print("Setting the webcam (about 15 seconds).", flush=True)
        for k in range(args.places):
            if k:
                _carry(args, cam.light, clock, k)
            for again in (True, False):
                shots = [] if args.keep_photos else None
                try:                                                   # the settings again at each place: nearer or further is brighter or darker
                    trouble = cam.ready()
                    print(("... " + trouble + "\n" if trouble else "") + f"Scan {k + 1} of {args.places}{', quick' if quick else ''}: about {Q.seconds(cam) if quick else Q.careful_seconds(cam):.0f} seconds. "
                          "Stand still and out of the light.", flush=True)
                    r = Q.scan(cam, keep=shots) if quick else Q.careful(cam)
                except Stop as ex:
                    if quick or ex.kind not in ("moving", "unusable"):
                        raise
                    print(f"... {ex}. Going on with the quick scan, which does not wait.", flush=True)
                    cam, quick = Q.Steady(light, camera, clock, average=3, log=say), True
                    cam.ready()
                    print(f"Quick scan: about {Q.seconds(cam):.0f} seconds.", flush=True)
                    r = Q.scan(cam, keep=shots)
                f = s.numbered("quick" if quick else "careful")
                SC.save(r, f)
                if shots:
                    import numpy as np
                    np.savez_compressed(f / "photos.npz", names=np.array([n for n, _ in shots]), photos=np.stack([np.clip(np.rint(p), 0, 255).astype(np.uint8) for _, p in shots]))
                if not r["no"] or not again or args.anyway:
                    break
                print("NOT GOOD ENOUGH: " + " ".join(r["no"]) + "\nScanning once more.", flush=True)
            got.append((f, r))
            print(f"Done in {r['seconds']:.0f} seconds: {r['trusted']:.0%} of what is lit was measured. Picture: {f / 'confidence.png'}")
            print("\n".join("  ! " + w for w in r["why"]))
            if r["no"] and not args.anyway:
                break                                                  # no use in carrying the webcam
    finally:
        camera.close()
        display.close()
    return got


def _scored(r):
    return dict(r, trusted=float((r["ok"] & r["direct"]).sum() / max(r["direct"].sum(), 1))) if "direct" in r else r


def _refused(why, folders, use):
    print("\nNO. This result is not good enough" + (", and Stage was NOT given it: it keeps the form it had." if use else ".") + "\n  - " + "\n  - ".join(why)
          + f"\nThe scans are kept. To use them all the same: entheoloom rig form {folders} --anyway" + (f' --use "{use}"' if use else ""))
    return 1


def do_space(args):
    from . import form as FO, roomfit as F, scan as SC, space as SP
    known = json.loads(Path(args.lens).read_text(encoding="utf-8")) if args.lens else None
    if len(args.scan) < 2 and known is None:
        raise ValueError("a room needs two scans or more, from places at least a step apart")
    try:
        got = [_scored(SC.with_photo(SC.completed(SC.load(Path(f))), Path(f))) for f in args.scan]
    except (OSError, KeyError) as ex:
        raise ValueError(f"not a finished scan: {ex}") from None
    if args.seat is not None and not 1 <= args.seat <= len(got):
        raise ValueError(f"--seat takes 1 to {len(got)}: the number of a scan in the order given")
    print("Working out the room (about a minute).", flush=True)
    say = lambda t: print("... " + t, flush=True)
    try:
        r = FO.lenses(got, known, say=say)
        s = SP.build(r, got, say=say)
        plan = Path(args.map) if args.map else Path(args.use) / "mapping.json" if args.use else None
        things = SP.mapped(plan, r["projector"].size) if plan is not None and (args.map or plan.exists()) else []
        if things:
            say(f"{len(things)} mapped things give their outlines")
            s = SP.outlined(s, things, tuple(int(v) for v in r["projector"].size))
        else:
            print("No mapped things: leaves are only as exact as the scan. Map them first (role: object) and run this again for clean edges.")
    except F.TooLittle as ex:
        print(f"No room: {ex}")
        return 1
    out = (Path(args.out) if args.out else Path(args.scan[0]).parent) / "space.npz"
    SP.save(s, r, out, args.seat)
    print(f"The room is in {out}. It shows your room: keep it to yourself, like the scans.")
    if args.use:
        SP.save(s, r, Path(args.use) / "space.npz", args.seat)
        print(f"Stage uses it now ({args.use}). In the panel: MAPPING, Room look, then Shadows or Sanctuary. Sanctuary opens in a surface that is a cloth (its setting In the room).")
    return 0


def do_form(args):
    from . import form as FO, roomfit as F, scan as SC
    only = None
    if args.only:
        try:
            only = [int(x) for x in args.only.split(",")]
        except ValueError:
            raise ValueError("--only takes numbers, like 1,3") from None
    known = json.loads(Path(args.lens).read_text(encoding="utf-8")) if args.lens else None
    if known is not None and not {"projector", "cameras"} <= set(known):
        raise ValueError(f"{args.lens} does not hold lenses: it wants a room.json of `rig room`, or a lens.json of this command")
    s = None
    if args.scan:
        try:
            got = [(Path(f), _scored(SC.with_photo(SC.completed(SC.load(Path(f))), Path(f)))) for f in args.scan]
        except (OSError, KeyError) as ex:
            raise ValueError(f"not a finished scan: {ex}") from None
    else:
        if args.places == 1 and known is None:
            raise ValueError("from one place no depth can be told without knowing the lenses: add --lens ROOM.JSON, or leave --places at 2")
        if not agree(args):
            return 2
        s = open_session(args, new=True)
        got = _scan_places(args, s)
    folders = " ".join(f'"{f}"' for f, _ in got)
    from .quick import judge
    no = [f"scan {f.name}: {w}" for f, v in got for w in (v["no"] if "no" in v else judge(v) if "direct" in v else [])]
    if no and not args.anyway:
        return _refused(no, folders, args.use)
    print("Working out the form (10 to 30 seconds).", flush=True)
    try:
        r = FO.lenses([v for _, v in got], known, say=lambda t: print("... " + t, flush=True))
        f = FO.build(r, [v for _, v in got], walls=args.walls, only=only, gap=min(max(args.gap, 0.0), 0.1))
    except F.TooLittle as ex:
        print(f"No form: {ex}\nThe scans are kept. To try again with them: entheoloom rig form {folders}")
        return 1
    out = Path(args.out) if args.out else (s or SE.Session.new(SE.default_home())).numbered("form")
    FO.save(f, out / "form.npz")
    import cv2
    cv2.imwrite(str(out / "form.png"), FO.picture(f)[..., ::-1])
    if len(got) > 1 and known is None and max(r["off"]) < 1.0:
        P, c = r["projector"], r["cameras"][0]
        (out / "lens.json").write_text(json.dumps(dict(projector=dict(focal=P.focal, centre=list(P.centre), size=list(P.size)), cameras=[dict(focal=c.focal, bend=c.bend, size=list(c.size))]), indent=1), encoding="utf-8")
    print("\n" + "\n".join(f.report["words"]))
    for e in f.report["each"]:
        print(f"  piece {e['number']}: {e['share']:.1%} of the picture, {e['far']:.2f} times the middle distance away")
    print(f"Look at it: {out / 'form.png'}")
    if f.report["no"] and not args.anyway:
        return _refused(f.report["no"], folders, args.use)
    if args.use:
        FO.save(f, Path(args.use) / "form.npz")
        print(f"Stage uses this form now ({args.use}). In the panel: MAPPING, Room look, then Lamp, Waves or Crystals.")
    if f.report["pieces"] > 1:
        print(f"To use only some pieces: entheoloom rig form {folders} --only 1" + (f' --lens "{args.lens}"' if args.lens else "") + (f' --use "{args.use}"' if args.use else ""))
    if (out / "lens.json").exists():
        print(f'Next time, as long as the projector\'s zoom is not touched, one place is enough: --places 1 --lens "{out / "lens.json"}"')
    return 0


def do_picture(args):
    """0: all good or nothing to complain of; 3: something to look at; 4: something is wrong."""
    import numpy as np

    from ..picturecheck import photos
    from . import indicators as I, scan as SC
    try:
        bases = [(Path(b).name, SC.load(Path(b))) for b in args.base]
    except (OSError, KeyError) as ex:
        raise ValueError(f"not a finished scan: {ex}") from None
    if args.save:
        out = Path(args.save)
        if out.suffix.lower() != ".npz":
            raise ValueError("--save must end in .npz")
        SE.outside_any_repo(out.resolve().parent)
    if args.photos:
        try:
            with np.load(args.photos) as z:
                names = ("dark", "even", "coded") if "dark" in z.files else z.files[:3]
                three = [z[k].astype(np.float32) for k in names]
        except (OSError, KeyError) as ex:
            raise ValueError(f"not three kept photos: {ex}") from None
        size, stirred = bases[0][1]["size"] if bases else (1920, 1080), False
    else:
        display, camera, clock, _ = devices(args)                     # still pictures no brighter than 82 %: there is nothing to agree to but the webcam, and that was asked for by name
        try:
            cam = Shooter(Light(display, clock), camera, clock, log=print)
            size = tuple(display.size)
            three, stirred = photos(cam, size)
        finally:
            try:
                display.close()
            finally:
                camera.close()
        if args.save:
            np.savez_compressed(args.save, dark=three[0], even=three[1], coded=three[2])
    worst = "good"
    for name, scan in bases or [("", None)]:
        if scan is not None and tuple(scan["size"]) != tuple(size):
            print(f"{name}: that scan was made at another projector resolution, not compared")
            continue
        got = I.read(*three, tuple(size), scan if three[1].any() else None, stirred)
        print(f"== against {name}" if name else "== without a scan")
        for x in got["lights"]:
            print(f"  {x['state']:5s} {x['title']}: {x['words']}" + ("  " + ", ".join(f"{k} {v}" for k, v in x["numbers"].items()) if x["numbers"] else ""))
        worst = max(worst, I.worst(got["lights"]), key=lambda s: ("none", "good", "look", "stop").index(s))
    print(f"Altogether: {worst}")
    return dict(look=3, stop=4).get(worst, 0)


def do_merge(args):
    import cv2

    from . import mapshow as MS, places as PL, scan as SC, silhouettes as SL, views as V
    out = Path(args.out)
    if out.suffix.lower() != ".json":
        raise ValueError("--out must end in .json")
    try:
        scans = [SC.with_photo(SC.completed(SC.load(Path(f))), Path(f)) for f in args.scan]
    except (OSError, KeyError) as ex:
        raise ValueError(f"not a finished scan: {ex}") from None
    for f, s in zip(args.scan[1:], scans[1:]):
        if s["size"] != scans[0]["size"]:
            raise ValueError(f"{f} was made at another projector resolution")
        c = V.compare(scans[0], s)
        print(f"{f}: {c['words']}")
        if c["verdict"] == "other":
            raise ValueError("these scans do not belong together: the projector or the things moved in between")
    together = PL.Together()
    for i, f in reversed(list(enumerate(args.scan))):
        together.add(f, {args.scan[j]: PL.relation(scans[j], scans[i])[0] for j in range(i + 1, len(scans))})
    for f, r in together.of(args.scan[0]).items():
        if r == "moved":
            raise ValueError(f"the projector was moved between {f} and {args.scan[0]}: a map from both would be wrong everywhere")
        print(f"{f}: " + ("the projector stood still" if r == "still" else "whether the projector stood still cannot be seen from places so far apart: be sure of it yourself"))
    print(V.coverage(scans)["words"])
    surf, more = SL.scene(scans)
    if not surf:
        raise ValueError("nothing flat was found in these scans")
    for w, m, role in zip(more["walls"], more["areas"], more["roles"]):
        print(f"  {role}: {m.mean():.1%} of the picture, flat to {w['worst']:.1f} photo pixels")
    for t in more["things"]:
        print(f"  {t['name']}, in front: {t['area']:.2%}")
    gone = more["unseen"]
    if gone.mean() > 0.0005:
        import numpy as np
        ys, xs = np.nonzero(gone)
        print(f"  Not seen by any camera: {gone.mean():.1%} of the picture, most of it near ({int(np.median(xs))}, {int(np.median(ys))}). It is treated as wall. "
              "A scan or a photo from another side would settle it (red in the picture).")
    out.write_text(json.dumps(dict(size=list(scans[0]["size"]), surfaces=surf), indent=1), encoding="utf-8")
    cv2.imwrite(str(out.with_suffix(".png")), _with_unseen(MS.colours(surf, scans[0]["size"]), gone)[..., ::-1])
    print(f"Written: {out} and {out.with_suffix('.png')}")
    return 0


def do_show(args):
    from . import mapshow as MS, scan as SC
    surf, size = MS.load(args.map)
    if args.sim and not args.session:
        raise ValueError("a simulated room needs --session FOLDER: its made-up photos must not land among real ones")
    if not agree(args):
        return 2
    s = open_session(args)
    runs = sorted(p.parent for p in s.folder.glob("runs/*/decode.npz"))
    use = Path(args.against) if args.against else runs[-1] if runs else None
    scan = SC.load(use) if use else None
    display, camera, clock, draw = devices(args)
    try:
        if tuple(display.size) != size:
            raise ValueError(f"the map is for {size[0]} x {size[1]}, the projector runs at {display.size[0]} x {display.size[1]}")
        cam = Shooter(Light(display, clock), camera, clock, log=print)
        camera.lock()
        cam.measure_delay()
        cam.expose()
        if scan is not None and (scan["size"] != size or scan["ok"].shape != tuple(camera.size)[::-1]):
            print("The scan is of another size: photographs only, no check.")
            scan = None
        folder = s.numbered("map")
        MS.show(cam, draw, surf, folder, scan, args.hold)
    finally:
        camera.close()
        display.close()
    print(f"Photos and report: {folder}")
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
        if args.do == "pattern":
            return do_pattern(args)
        if args.do in ("photo", "picture", "merge", "show", "room", "form", "space"):
            return dict(photo=do_photo, picture=do_picture, merge=do_merge, show=do_show, room=do_room, form=do_form, space=do_space)[args.do](args)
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
