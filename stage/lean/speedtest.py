"""`entheoloom speed-test`: can this small computer play a mapped show? About ten minutes, one command, one text file at the end.

Part 1 plays patterns it makes itself through the real Stage in Lean Mode, with more and more mapping, and times every picture
(stage.lean.speedstages). Part 2, only after a yes, tries the camera and one small stripe scan (stage.lean.camtest).

All questions come at the start. Library, settings and results live in a temporary folder that is deleted; the only thing
left behind is the text file (and photos, if they were asked for). The text holds no name of a person, computer, camera
or folder. Each part runs in a process of its own, so a crash in a driver ends that part and not the report."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import speedstages as D

INTRO = """
EntheoLoom speed test
=====================
It shows moving patterns on the projector (or on this screen when there is none) for about ten minutes and times them.
Leave the computer alone meanwhile, and close other programs. Plug it into the mains.
To end it early press Esc, tap the picture twice quickly, or close this window.
"""
CAMERA = """
Part 2, optional: the camera. It would open this computer's camera for a few minutes and show slowly changing black and white
stripes on the projector (soft fades, at most two changes a second). People who are sensitive to changing light should not
watch. A box on this screen stops it at once. The pictures stay in memory and are thrown away; only numbers are kept. It needs a projector as a second screen.
Test the camera too?"""
WHY = dict(asked="It was ended early with Esc or two taps.", hot="It ended itself: the processor got too hot and was slowed down.", slow="It ended itself: even the lightest task was far too slow.",
           load="It ended itself: the test loops did not load in time.", error="Stage could not go on.", done="")


# ---------------------------------------------------------------------------------------------- the questions

def ask(words, stdin="console", seconds=60.0):
    """A yes or no question. No is the answer when nobody is there, nobody answers in time, or anything but y is typed."""
    if stdin is None or (stdin == "console" and not (sys.stdin and sys.stdin.isatty())):
        return False
    print(words + f"  Type y for yes. No answer in {seconds:.0f} seconds means no.  [y/N] ", end="", flush=True)
    if sys.platform != "win32":
        return input().strip().lower() in ("y", "yes")
    import msvcrt
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if msvcrt.kbhit():
            key = msvcrt.getwch().lower()
            print(key if key.isprintable() else "")
            return key == "y"
        time.sleep(0.05)
    print("no")
    return False


def _cameras():
    from ..rig.devices import camera_names
    try:
        return camera_names()
    except Exception:                                            # noqa: BLE001  no ffmpeg to ask: camera 0 is tried
        return []


def questions(ask=ask, cameras=_cameras):
    if not ask(CAMERA):
        return dict(camera=False, keep=False, which=None)
    from .camtest import choose
    names = cameras()
    keep = ask("\nKeep the scan's photos in a folder beside the result? They show the room.")
    return dict(camera=True, keep=bool(keep), which=choose(names) if names else 0)


# ---------------------------------------------------------------------------------------------- the text file

def machine_facts():
    from . import machine
    d = dict(kind="machine", **machine.facts())
    root = Path(__file__).resolve().parents[2]
    try:
        mark = json.loads((root / "installed.json").read_text(encoding="utf-8"))
        d["version"], d["how"] = f"{mark.get('version')} {mark.get('commit')}", "setup file"
    except (OSError, ValueError):
        d["how"] = "source"
        try:
            d["version"] = subprocess.run(["git", "rev-parse", "--short=10", "HEAD"], cwd=root, capture_output=True, text=True, timeout=20).stdout.strip() or "unknown"
        except (OSError, subprocess.SubprocessError):
            d["version"] = "unknown"
    return d


def clean(words):
    """Words from an error without folders, and without the user's and the computer's name."""
    import getpass
    import socket
    words, names = re.sub(r"\w+://\S+", "(an address)", str(words)), []
    for fn in (getpass.getuser, socket.gethostname, lambda: Path.home().name):
        try:
            names.append(fn())
        except Exception:                                        # noqa: BLE001
            pass
    for n in names:
        if n and len(n) > 2:
            words = re.sub(re.escape(n), "(name)", words, flags=re.I)
    # a path may hold spaces: everything from the drive letter to the closing quote or the end of the line goes
    return re.sub(r"[A-Za-z]:[\\/][^'\"\n]*|(?<!\w)/(?:home|Users)/[^'\"\n]*", "(a file)", words)[:300]


def sentence(r):
    s = D.words(r)
    if r.get("long"):
        s += ", for more than a minute without a pause"
    if r.get("skipped"):
        return f"{s}: not measured ({r['skipped']})."
    if r.get("note"):
        return f"{s}: not measured ({r['note']})."
    if r["held"]:
        spare = max(0, round(100 * (1 - r["work_p95"] * D.TARGET / 1000))) if r.get("work_p95") and not r.get("long") else None
        return f"{s}: 30 fps held" + (f", {spare} % of the time to spare." if spare is not None else ".")
    if r.get("cut"):
        return f"{s}: 30 fps not held ({r['fps']:.0f} fps, far too slow, cut short)."
    if r["fps"] >= D.HELD_FPS:
        return f"{s}: 30 fps not held (on average yes, but {100 * r['late']:.0f} % of the pictures came late)."
    return f"{s}: 30 fps not held ({r['fps']:.0f} fps)."


def verdict(stages):
    """In two or three sentences: what to play on this computer."""
    got = [r for r in stages if r.get("held") and not r.get("long")]
    if not stages or not any(r.get("held") is not None for r in stages):
        return []
    out = ["", "IN SHORT"]
    if not got:
        return out + ["Not even the lightest task held 30 pictures a second here."]
    for size in dict.fromkeys(tuple(r["size"]) for r in stages if not r.get("skipped")):
        for draw in dict.fromkeys(r.get("draw", "full") for r in stages if tuple(r["size"]) == size):
            best = max((r for r in got if tuple(r["size"]) == size and r.get("draw", "full") == draw and r["mapping"] != "none"),
                       key=lambda r: (D.WEIGHT[r["mapping"]], r["loops"]), default=None)
            how = f"projector picture {size[0]} x {size[1]}" + (f", surfaces drawn at {draw.replace('x', ' x ')}" if draw != "full" else ", surfaces drawn as large as the picture" if size != D.SMALL else "")
            out.append(f"{how}: " + (f"the most that held was {D.WORDS[best['mapping']]} with {best['loops']} loop{'s' if best['loops'] > 1 else ''}." if best else "no mapping held 30 pictures a second."))
    return out


def _table(rows):
    head = ("size", "loops", "mapping", "fps", "late%", "frame", "f95", "work", "w95", "gpu", "g95", "MB", "clipMB", "cpu%", "all%", "clock%", "min%")
    lines = [head]
    for r in rows:
        if r.get("skipped"):
            continue

        def n(key, k=1.0, d=1):
            v = r.get(key)
            return "-" if v is None else f"{v * k:.{d}f}"
        lines.append((f"{r['size'][0]}x{r['size'][1]}", str(r["loops"]), r["mapping"] + (" small" if r.get("draw", "full") != "full" else "") + ("*" if r.get("long") else ""), n("fps"), n("late", 100), n("frame_mean"), n("frame_p95"), n("work_mean"), n("work_p95"),
                      n("gpu_mean"), n("gpu_p95"), n("rss_mb", d=0), n("clips_mb", d=0), n("cpu", 100, 0), n("cpu_all", 100, 0), n("clock_mean", 100, 0), n("clock_min", 100, 0)))
    wide = [max(len(x[i]) for x in lines) for i in range(len(head))]
    return ["  ".join(v.rjust(w) if i != 2 else v.ljust(w) for i, (v, w) in enumerate(zip(x, wide))).rstrip() for x in lines]


def _camera(rows):
    by = {r["what"]: r for r in rows}
    out = []
    if by.get("list"):
        n = by["list"]["count"]
        out.append(f"Cameras found: {n}" + (f" ({', '.join(by['list']['sides'])})." if n else " (their names could not be asked; the first one is tried)."))
    o = by.get("opencv")
    if o:
        out.append(f"OpenCV {o['version']} runs here." if o["version"] else "OpenCV is missing, so nothing about the camera could be tested. (From the source: pip install opencv-python.)")
    z = by.get("sizes")
    if z:
        for s in z["list"]:
            got = f"{s['got'][0]} x {s['got'][1]} at {s['fps'] or '?'} pictures a second" if s["got"] else "nothing"
            out.append(f"Camera ({z['camera']}), asked for {s['asked'][0]} x {s['asked'][1]}: {got}.")
    s = by.get("settings")
    if s:
        out.append(f"Held still at {s['size'][0]} x {s['size'][1]}: exposure {s.get('exposure')}, gain {s.get('gain')}, white balance {s.get('white_balance')}, focus {s.get('focus')}.")
    if by.get("noise"):
        out.append(f"Noise with a dark wall: {by['noise']['levels']} grey levels; the dark wall itself: {by['noise']['black']}.")
    if by.get("delay"):
        out.append(f"The camera shows a change {by['delay']['seconds']} s after the projector.")
    r = by.get("scan")
    if r:
        out.append(f"Scan: {100 * r['trusted']:.0f} % of the lit picture was measured (the lit part is {100 * r['lit']:.0f} % of the photo), to {r['sigma_px']} projector pixels; {r['pictures']} pictures in {r['seconds']} s, "
                   f"{r['seconds_per_picture']} s each, {r['discarded']} thrown away.")
        out.append(f"Working it out: {r['processing_s']} s for the map, {r['shapes_s']} s for the shapes ({r['shapes']} found). Memory: {r['peak_mb']} MB at most, {r['before_mb']} MB before the scan. "
                   f"Camera {r['camera'][0]} x {r['camera'][1]}, projector {r['projector'][0]} x {r['projector'][1]}.")
        out += [f"Note: {clean(w)}." for w in r["why"]]
    t = by.get("touch")
    if t and t["taps"] is not None:
        out.append(f"Taps counted on the own screen while the projector showed stripes: {t['taps']}. The projector's window was {'still there' if t['projector_alive'] else 'gone'} afterwards.")
    if by.get("stopped"):
        out.append(f"The camera part stopped: {clean(by['stopped']['words'])}.")
    return out


def report(rows):
    m, stages, camera, errors, log, end, loaded = {}, [], [], [], [], None, None
    for r in rows:
        k = r.get("kind")
        if k == "machine":
            m.update({a: b for a, b in r.items() if a != "kind" and b is not None})
        elif k == "stage":
            stages.append(r)
        elif k == "camera":
            camera.append(r)
        elif k == "error":
            errors.append(clean(r["words"]))
        elif k == "log":
            log.append(r["words"])
        elif k == "end":
            end = r["why"]
        elif k == "loaded":
            loaded = r["seconds"]
    out = ["EntheoLoom speed test, Lean Mode with projection mapping", time.strftime("%Y-%m-%d"), ""]
    out += [f"Computer: {m.get('model', 'unknown')}, {m.get('cpu', 'unknown processor')}, {m.get('cores', '?')} threads, {m.get('ram_mb', '?')} MB memory, Windows {m.get('windows', '?')}, power: {m.get('power', '?')}",
            f"Graphics: {m.get('gpu', 'unknown')}, OpenGL {m.get('gl', '?')}; graphics time {'measured' if m.get('gpu_timer') else 'not offered by the driver'}",
            f"Screen: {'x'.join(map(str, m['screen'])) if m.get('screen') else '?'}, {m.get('screens', '?')} connected{', window hidden (not a real run)' if m.get('hidden') else ''}",
            f"EntheoLoom {m.get('version', 'unknown')} ({m.get('how', '?')}), Lean profile {m.get('lean', '?')}, Python {m.get('python', '?')}", ""]
    if not stages:
        out.append("No stage was measured.")
    if end is None:
        out.append("The test ended before its end, so something went wrong; what was measured until then is below.")
    elif WHY.get(end, ""):
        out.append(WHY[end])
    out += [f"Problem: {e}" for e in errors]
    if log:
        out += ["Its last words:"] + [f"  {x}" for x in log]
    if stages:
        out += ["", "PART 1. WHAT IT CAN PLAY (three loops of 1280 x 720 are in memory all the time)", ""] + [sentence(r) for r in stages]
    out += verdict(stages)
    out += ["", "PART 2 (CAMERA): " + ("NOT ASKED FOR" if not camera else "WHAT THE CAMERA CAN DO")] + ([""] + _camera(camera) if camera else [])
    if stages:
        out += ["", "NUMBERS", "frame: ms from picture to picture. work: ms of it that were needed. gpu: ms on the graphics chip. f95, w95, g95: 95 of 100 are below this.",
                "MB: memory. clipMB: clips on the graphics chip. cpu%: this program, all%: everything. clock%: processor speed, 100 is its nominal speed; min%: lowest seen.",
                "small: the surfaces were drawn at 960 x 540 and stretched once, as EntheoLoom does by itself in Lean Mode. "
                "* the long stage, which also waits for the screen. " + (f"Loading took {loaded} s." if loaded is not None else ""), ""] + _table(stages)
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------- running it

def _rows(path):
    out = []
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass                                             # the last line of a crash
    except OSError:
        pass
    return out


def desktop():
    """The person's desktop, else their own folder."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as k:
            p = Path(os.path.expandvars(winreg.QueryValueEx(k, "Desktop")[0]))
            if p.is_dir():
                return p
    except (ImportError, OSError):
        pass
    return Path.home()


def _worker(module, config, tmp, show=lambda row: None, stall=240.0, limit=1500.0):
    """One part in a process of its own. Its rows are shown as they come. Returns the exit code, None when Ctrl C ended it, "stuck"
    when nothing came for `stall` seconds or it took longer than `limit`. It ends by itself when this window is closed (orphan.py)."""
    config = dict(config, tmp=str(tmp))
    cfg, out = tmp / f"{module.rsplit('.', 1)[1]}.json", Path(config["out"])
    cfg.write_text(json.dumps(config), encoding="utf-8")
    seen = len(_rows(out))
    with open(tmp / "worker.log", "ab") as log:
        p = subprocess.Popen([sys.executable, "-u", "-m", module, str(cfg)], cwd=str(Path(__file__).resolve().parents[2]), stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                             env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        t0 = heard = time.monotonic()
        try:
            while True:
                code = p.poll()
                rows = _rows(out)
                for r in rows[seen:]:
                    show(r)
                now = time.monotonic()
                heard = now if len(rows) > seen else heard
                seen = len(rows)
                if code is not None:
                    return code
                if now - heard > stall or now - t0 > limit:
                    p.kill()
                    p.wait(15)
                    return "stuck"
                time.sleep(0.3)
        except KeyboardInterrupt:
            p.terminate()
            p.wait(15)
            return None


def _show(row):
    if row.get("kind") == "stage":
        print("  " + sentence(row), flush=True)
    elif row.get("kind") == "camera":
        for line in _camera([row]):
            print("  " + line, flush=True)


def _last_words(tmp, n=14):
    """The end of a failed worker's log, for whoever reads the report."""
    try:
        lines = [x.rstrip() for x in (tmp / "worker.log").read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
    except OSError:
        return []
    return [dict(kind="log", words=clean(x)) for x in lines[-n:]]


def _why_failed(tmp):
    """The last useful line of a worker that failed, for the report."""
    try:
        lines = [x.strip() for x in (tmp / "worker.log").read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
    except OSError:
        return None
    told = [x for x in lines if "could not start" in x or "stopped by an error" in x or re.match(r"\w*(Error|Exception)\b", x)]
    return (told or lines or [None])[-1]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="entheoloom speed-test", description="Can this small computer play a mapped show? About ten minutes; one text file at the end.")
    ap.add_argument("--out", type=Path, help="where the text file goes (default: the desktop)")
    ap.add_argument("--no-questions", action="store_true", help="ask nothing: part 1 only")
    ap.add_argument("--quick", action="store_true", help="very short stages, only to see that it runs")
    ap.add_argument("--hidden", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    from entheoloom import cli, paths
    _run, live = cli._running(paths.state())
    if live:
        print("EntheoLoom is playing. Close it first, then start the speed test again.")
        return 1
    print(INTRO)
    want = dict(camera=False, keep=False, which=None) if a.no_questions else questions()
    target = a.out or desktop() / f"EntheoLoom speed test {time.strftime('%Y-%m-%d %H%M')}.txt"
    tmp = Path(tempfile.mkdtemp(prefix="entheoloom_speed_"))
    out = tmp / "rows.jsonl"

    def save(text):
        """The file's place: the desktop, or where Windows lets us (it can protect the desktop)."""
        for p in (target, Path.home() / target.name, Path(__file__).resolve().parents[2] / target.name, Path(tempfile.gettempdir()) / target.name):
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text, encoding="utf-8")
                return p
            except OSError:
                pass
        return None

    def add(row):
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    try:
        add(machine_facts())
        try:
            from . import patterns
            shape = dict(D.LOOPS, count=12) if a.quick else D.LOOPS
            print("\nMaking the test loops (up to a minute)...", flush=True)
            ids = patterns.make_library(tmp / "library", **shape)
            print("Part 1: about ten minutes. The picture appears in a moment.\n", flush=True)
            code = _worker("stage.lean.speedstages", dict(out=str(out), ids=ids, library=str(tmp / "library"), state=str(tmp / "state"), hidden=a.hidden, quick=a.quick), tmp, _show)
            if code == "stuck":
                add(dict(kind="error", words="part 1 did not answer any more and was ended"))
            elif code:
                add(dict(kind="error", words=f"part 1 ended with code {code}: {clean(_why_failed(tmp))}"))
            if code:
                for row in _last_words(tmp):
                    add(row)
            if want["camera"] and code is not None:
                save(report(_rows(out)))                         # whatever the camera's driver does, part 1 is safe
                print("\nPart 2: the camera. Darken the room if you can. Stripes appear on the projector.\n", flush=True)
                shutil.rmtree(tmp / "library", ignore_errors=True)
                from .camtest import facing
                names = _cameras()
                add(dict(kind="camera", what="list", count=len(names), sides=[facing(n) for n in names]))
                keep = None
                if want["keep"]:
                    keep = target.with_suffix("")
                    keep.mkdir(parents=True, exist_ok=True)
                i = want["which"] or 0
                code = _worker("stage.lean.camtest", dict(out=str(out), index=i, side=facing(names[i]) if i < len(names) else "unknown side", keep=str(keep) if keep else None), tmp, _show, limit=660.0)
                if code == "stuck":
                    add(dict(kind="camera", what="stopped", why="stuck", words="the camera or its driver did not answer any more"))
                elif code:
                    add(dict(kind="camera", what="stopped", why="error", words=f"part 2 ended with code {code}"))
        except KeyboardInterrupt:
            add(dict(kind="end", why="asked"))
        except (OSError, MemoryError, ImportError) as ex:
            add(dict(kind="error", words=f"{type(ex).__name__}: {ex}"))
        text = report(_rows(out))
        print("\n" + text)
        target = save(text)
    finally:
        for _ in range(5):                                       # Windows holds files of a process that has just ended
            shutil.rmtree(tmp, ignore_errors=True)
            if not tmp.exists():
                break
            time.sleep(0.5)
    print(f"Done. The result is in this file, please send it back:\n  {target}" if target else
          "Done, but no file could be written. Please copy the text above, or take a picture of it.")
    return 0 if any(r.startswith("PART 1") for r in text.splitlines()) else 1


if __name__ == "__main__":
    sys.exit(main())
