"""The `entheoloom` command: one front door for the whole project.

    entheoloom                  play (start Stage, the live program)
    entheoloom make LOOK        render seamless loops with Loop Studio
    entheoloom import FILE      turn a video or image into loops
    entheoloom doctor           check that this machine has what it needs
    entheoloom help             every command

Each command is a thin wrapper: the work is done by the same programs `python -m stage`, `python -m studio.export`
and `python -m loopkit.ingest` run. What the wrapper adds is one name, the project's own loop library as the default
from any folder, a note of the running show so `status` and `stop` can find it, and the checks in `doctor`.
"""
import difflib
import importlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Callable, NamedTuple, Optional

from . import __version__, paths, private

ROOT = Path(__file__).resolve().parents[1]
RUN_FILE = "entheoloom.run.json"
STOP_FILE = "entheoloom.stop"
TEST_FOLDERS = ("stage", "loopkit", "studio", "entheoloom")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)            # helpers never flash a console over the show


def default_library() -> Path:
    return paths.library()


def default_state() -> Path:
    return paths.state()


# ---------------------------------------------------------------------------------------------------- small helpers
def _say(text=""):
    print(text)


def _err(text):
    print(text, file=sys.stderr)


def _has_option(argv, name):
    return any(a == name or a.startswith(name + "=") for a in argv)


def play_option(argv, name, default):
    """The value of `--name VALUE` or `--name=VALUE` in argv, else the default."""
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def _with_library(argv):
    """argv with the project's own library added, unless the caller named one or only asked for help."""
    argv = list(argv)
    if _has_option(argv, "--library") or "-h" in argv or "--help" in argv:
        return argv
    return argv + ["--library", str(default_library())]


def _run_target(target, argv):
    """Run another program of the project in this process: its main(argv), and its exit code."""
    mod = importlib.import_module(target)
    try:
        if target == "stage.render.sheet":                # this one reads sys.argv itself
            old = sys.argv
            sys.argv = ["entheoloom preview effects"] + list(argv)
            try:
                code = mod.main()
            finally:
                sys.argv = old
        else:
            code = mod.main(list(argv))
    except SystemExit as ex:
        code = ex.code
    if code is None:
        return 0
    return code if isinstance(code, int) else 1


# ------------------------------------------------------------------------------------------- the note of a running show
def read_run(state):
    """The note the playing program left in its state folder ({pid, port, host, started}), or None."""
    try:
        d = json.loads((Path(state) / RUN_FILE).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) and isinstance(d.get("pid"), int) else None
    except (OSError, ValueError):
        return None


def write_run(state, port, host, started=None, url=None):
    state = Path(state)
    state.mkdir(parents=True, exist_ok=True)
    try:
        port = int(port)                                  # a number, whether it came from the command line or the server
    except (TypeError, ValueError):
        pass
    note = dict(pid=os.getpid(), port=port, host=host, started=time.time() if started is None else started)
    path = state / RUN_FILE
    if url:                                               # the panel's address with its key: `ctl` and a second start use it
        if private.write(path, json.dumps(dict(note, url=url))):
            return
        if paths.installed() is not None:                 # kept in the person's own profile, and a second start needs it
            note["url"] = url
    path.write_text(json.dumps(note), encoding="utf-8")


def panel_key(run):
    """The panel's key from the note of a running show, or None."""
    try:
        return urllib.parse.parse_qs(urllib.parse.urlsplit(run["url"]).query)["k"][0]
    except (TypeError, KeyError, ValueError, AttributeError):
        return None


def _note_bound_port(state, host):
    """Stage may bind another port than the one asked for (taken, or --port 0). Wrap its start_server so the run note
    is written again with the port the panel really has and its address with the key, and once more when the key is
    renewed. Returns a function that takes the wrap off; after it nothing is written any more."""
    app = importlib.import_module("stage.app")
    real = getattr(app, "start_server", None)
    if real is None:
        return lambda: None

    lock, over = threading.Lock(), threading.Event()

    def note(srv):
        try:
            with lock:                                    # two renewals at once: the note ends with the newer key
                if over.is_set():
                    return
                old = read_run(state) or {}
                write_run(state, port=srv.port, host=host, started=old.get("started"), url=getattr(srv, "local_url", None))
        except Exception:                                 # noqa: BLE001  the note is a convenience: never stop the show for it
            pass

    def start_server(*a, **k):
        rotated = k.get("on_token_rotated")

        def again(srv):                                   # the old address stops working: note the new one
            note(srv)
            if rotated is not None:
                rotated(srv)
        k["on_token_rotated"] = again
        srv = real(*a, **k)
        note(srv)
        return srv

    def unwrap():
        app.start_server = real
        with lock:
            over.set()
    app.start_server = start_server
    return unwrap


def clear_run(state):
    for name in (RUN_FILE, RUN_FILE + private.PART):
        try:
            (Path(state) / name).unlink()
        except OSError:
            pass


def _task_image(pid):
    """Windows: the image name of a running pid ("python.exe"), or "" when no such process."""
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=15,
                             creationflags=NO_WINDOW).stdout
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""
    for line in out.splitlines():
        cells = [c.strip('"') for c in line.split('","')]
        if len(cells) >= 2 and cells[1].strip('"') == str(int(pid)):
            return cells[0].strip('"').lower()
    return ""


def alive(pid):
    if os.name == "nt":
        return bool(_task_image(pid))
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def is_ours(pid):
    """True when that pid is a Python process running this program. A pid is reused by the system after its process
    ends, so a note left by a crashed run can point at something else: never close what is not ours."""
    try:
        import psutil
        words = " ".join(psutil.Process(int(pid)).cmdline()).lower()
        return "python" in words and ("entheoloom" in words or "-m stage" in words)
    except ImportError:
        pass
    except Exception:                                                        # noqa: BLE001  gone, or not ours to read
        return False
    if os.name == "nt":
        return _task_image(pid).startswith("python")
    return alive(pid)


def _end_now(pid):
    """End that process at once, with no chance to save."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], capture_output=True, text=True, timeout=30, creationflags=NO_WINDOW)
    else:
        import signal
        os.kill(int(pid), signal.SIGKILL)


def _ask_to_close(state, pid, force):
    """Ask the playing program to close. The polite way is a stop note in its state folder, which the program itself
    watches for and answers by ending as it does for Ctrl+Break (so the show is saved). `force` ends it at once."""
    if force:
        _end_now(pid)
    else:
        (Path(state) / STOP_FILE).write_text(str(int(pid)), encoding="utf-8")


def _clear_stop(state):
    try:
        (Path(state) / STOP_FILE).unlink()
    except OSError:
        pass


def _break_main():
    """End the show from another thread the way Ctrl+Break does: Stage turns that into a clean exit."""
    import signal
    signal.raise_signal(getattr(signal, "SIGBREAK", signal.SIGINT))


def watch_for_stop(state, on_stop=_break_main, every=0.25, done=None):
    """A background thread that calls on_stop once when a stop note appears in the state folder. `done` (an Event)
    ends the watch without stopping anything."""
    import threading
    done = done or threading.Event()
    note = Path(state) / STOP_FILE

    def watch():
        while not done.wait(every):
            if note.exists():
                _clear_stop(state)
                on_stop()
                return
    t = threading.Thread(target=watch, name="entheoloom-stop-watch", daemon=True)
    t.start()
    return done


def _running(state):
    """(note, True) for a live show of ours in that state folder; a stale note is removed and (None, False) returned."""
    run = read_run(state)
    if run is None:
        clear_run(state) if (Path(state) / RUN_FILE).exists() else None
        return None, False
    if alive(run["pid"]) and is_ours(run["pid"]):
        return run, True
    clear_run(state)
    return None, False


# ------------------------------------------------------------------------------------------------------- commands
def _play(argv):
    """Start Stage in this process. Relative folders are taken from where the command was typed."""
    argv = list(argv)
    if "-h" in argv or "--help" in argv:
        return _run_target("stage.app", argv)
    for name in ("--library", "--state"):
        for i, a in enumerate(argv):
            if a == name and i + 1 < len(argv):
                argv[i + 1] = str(Path(argv[i + 1]).resolve())
            elif a.startswith(name + "="):
                argv[i] = name + "=" + str(Path(a.split("=", 1)[1]).resolve())
    state = Path(play_option(argv, "--state", str(default_state())))
    run, live = _running(state)
    if live and run["pid"] != os.getpid():
        _say(f"EntheoLoom is already playing (process {run['pid']}, panel port {run.get('port')}).")
        _say("Stop it first with:  entheoloom stop")
        return 1
    os.chdir(ROOT)
    default_host = "0.0.0.0" if "--headless" in argv else "127.0.0.1"
    run_host = play_option(argv, "--host", default_host)
    write_run(state, port=play_option(argv, "--port", "8770"), host=run_host)
    _clear_stop(state)                                    # a note left over from an earlier run is not for this one
    done = watch_for_stop(state)
    unwrap = _note_bound_port(state, run_host)
    try:
        return _run_target("stage.app", argv)
    except KeyboardInterrupt:                             # a stop that arrived before Stage was ready to catch it
        return 0
    finally:
        unwrap()
        done.set()
        mine = read_run(state)
        if mine is None or mine.get("pid") == os.getpid():
            clear_run(state)


def cmd_play(argv):
    return _play(argv)


def cmd_tablet(argv):
    from stage.lean import tablet
    if "-h" in argv or "--help" in argv:
        _say("entheoloom tablet [--phone] [PLAY OPTIONS]: Lean Mode, the picture on the projector, the touch page here.")
        return 0
    _run, live = _running(Path(play_option(argv, "--state", str(default_state()))))
    if live:
        _say("EntheoLoom is already running. Close its window first.")
        return 1
    return _play(tablet.options(list(argv), Path(play_option(argv, "--library", str(default_library()))), say=_say))


def cmd_lean_pack(argv):
    argv = list(argv)
    if argv and argv[0] == "verify":                      # the same as: entheoloom bake verify-pack DIR
        return _run_target("stage.bake.cli", ["verify-pack"] + argv[1:])
    if argv and argv[0] in ("-h", "--help"):
        return _run_target("stage.bake.cli", ["pack"] + argv)
    return _run_target("stage.bake.cli", ["pack"] + _with_library(argv))


def cmd_ctl(argv):
    """`entheoloom ctl ...`: the running Stage's controls from a terminal, with the MCP server's tools and rules."""
    from . import ctl as _ctl
    return _ctl.main(argv, default_state(), say=_say, err=_err)


def cmd_recordings(argv):
    """`entheoloom recordings`: the recorder's files in the state folder, newest first (as the panel lists them)."""
    from stage.recorder import list_recordings
    folder = Path(play_option(argv, "--state", str(default_state()))) / "recordings"
    try:
        n = max(1, int(play_option(argv, "--last", "20")))
    except ValueError:
        _err("--last takes a whole number")
        return 2
    rows = list_recordings(folder, n)
    if "--json" in argv:
        _say(json.dumps(dict(folder=str(folder), recordings=rows), indent=2, default=str))
        return 0
    if not rows:
        _say(f"No recordings in {folder} yet. Record from the panel's REC button, or:  entheoloom demo-pilot")
        return 0
    _say(f"{len(rows)} recording{'s' if len(rows) != 1 else ''} in {folder} (newest first)")
    for r in rows:
        secs = f"  {r['secs']:.0f} s" if isinstance(r.get("secs"), (int, float)) else ""
        _say(f"  {r['name']}  {r['mb']:7.1f} MB{secs}")
    return 0


def cmd_lean(argv):
    """`entheoloom lean status|check`: Lean Mode's budgets and gate verdicts for the library or a pack (read-only)."""
    from . import lean_tools as _lt
    return _lt.main(argv, default_library(), default_state(), say=_say, err=_err)


def _wrap(target, library=False):
    def run(argv):
        return _run_target(target, _with_library(argv) if library else list(argv))
    return run


def cmd_preview(argv):
    kinds = {"looks": "studio.sheet", "effects": "stage.render.sheet"}
    if not argv or argv[0] not in kinds:
        _err("Say what to preview:  entheoloom preview looks [LOOK ...]   or   entheoloom preview effects [--clips a,b,c,d]")
        return 2
    return _run_target(kinds[argv[0]], argv[1:])


def cmd_looks(argv):
    import studio.looks as lk
    import studio.palettes as pal
    looks = []
    for name in lk.names():
        try:
            look = lk.load(name)
            looks.append(dict(name=name, title=look.title, family=look.family, palette=look.palette, beats=look.beats,
                              description=look.description))
        except Exception as ex:                                              # noqa: BLE001  one bad look must not hide the rest
            looks.append(dict(name=name, title="(could not be read)", family="", palette="", beats=None, description=str(ex)))
    if "--json" in argv:
        _say(json.dumps(dict(looks=looks, palettes=pal.names()), indent=2))
        return 0
    _say(f"Looks ({len(looks)}): make one with  entheoloom make NAME")
    width = max((len(x["name"]) for x in looks), default=4)
    for x in looks:
        _say(f"  {x['name']:<{width}}  {x['title']}  [{x['family']}, palette {x['palette']}]")
        if "--long" in argv and x["description"]:
            _say(f"  {'':<{width}}  {x['description']}")
    _say("")
    _say(f"Palettes ({len(pal.names())}): use with  --palettes a,b")
    _say("  " + ", ".join(pal.names()))
    if "--long" not in argv:
        _say("")
        _say("Add --long for a description of each look, --json for a list a program can read.")
    return 0


def cmd_demo_pilot(argv):
    """Record a silent demo: a local model picks the clips, Stage records itself, the file is checked."""
    from stage import demo_pilot as _dp
    if "-h" in argv or "--help" in argv:
        _dp.parse_args(["--help"])
    return _dp.main(list(argv))


def clip_row(slug, data):
    """One line of the library list from a clip's sidecar data."""
    w, h = data.get("width"), data.get("height")
    maps = data.get("control_maps") if isinstance(data.get("control_maps"), dict) else {}
    size = data.get("video_bytes")
    return dict(name=slug, beats=data.get("beats"), bpm=data.get("bpm"), size=f"{w}x{h}" if w and h else "?",
                codec=data.get("codec") or "?", alpha=data.get("alpha") not in (None, "none"), depth="depth" in maps,
                mb=round(size / 1048576.0, 1) if isinstance(size, (int, float)) else None,
                tags=list(data.get("tags") or []))


def cmd_model(argv):
    """Fetch the co-pilot's local model through Ollama (or check it with --check)."""
    from . import model_setup as _ms
    from stage import localmodel as _lm
    if "--list" in argv:
        return _ms.list_candidates(_say, as_json="--json" in argv)
    if _has_option(argv, "--use"):
        return use_model(play_option(argv, "--use", ""), Path(play_option(argv, "--state", str(default_state()))))
    if _has_option(argv, "--pick"):
        name = play_option(argv, "--pick", "")
        info = _ms.resolve(name)
        if info is None:
            _err(f"{name!r} is not one of the documented candidates. See them with:  entheoloom model --list")
            _err("(Any other Ollama model:  entheoloom model --model NAME)")
            return 2
        return _ms.setup(model=info["model"], check="--check" in argv, force="--force" in argv, info=info)
    return _ms.setup(model=play_option(argv, "--model", _lm.DEFAULT_MODEL), check="--check" in argv, force="--force" in argv)


def use_model(name, state):
    """`entheoloom model --use NAME|default`: the local model the co-pilot, the Assistant and the demo pilot ask when none is named
    (the `local_model` setting in the state folder). Downloads nothing."""
    from . import model_setup as _ms
    from stage import localmodel as _lm
    from stage.settings import Settings
    if _running(state)[1]:                                # Stage keeps its settings in memory and would write over this
        _err("EntheoLoom is playing. Close it first (entheoloom stop), then choose the model.")
        return 1
    s = Settings(Path(state) / "settings.json", log=lambda m: None)
    if name.strip().lower() in ("default", ""):
        s.update(local_model=None)
        _say(f"The co-pilot and the demo pilot ask the default model: {_lm.DEFAULT_MODEL}")
        return 0
    info = _ms.resolve(name)
    model = info["model"] if info else name.strip()
    try:
        s.update(local_model=model)
    except ValueError as ex:
        _err(f"Not a model name: {ex}")
        return 2
    _say(f"The co-pilot and the demo pilot now ask {model} when no model is named (from the next start).")
    _say("Fetch it if it is not here yet:  entheoloom model " + (f"--pick {info['short']}" if info else f"--model {model}"))
    _say("Back to the default:  entheoloom model --use default")
    return 0


def cmd_starter(argv):
    """Download the starter clips into the library (or list them with --list)."""
    from . import starter as _st
    lib = Path(play_option(argv, "--library", str(default_library())))
    url = play_option(argv, "--url", _st.DEFAULT_URL)
    only = [s for s in play_option(argv, "--only", "").split(",") if s] or None
    try:
        m = _st.read_manifest(url)
    except (OSError, ValueError) as ex:
        _say(f"Could not read the starter pack: {ex}")
        return 1
    groups = [s for s in play_option(argv, "--group", "").split(",") if s]
    base = "--group-only" not in argv
    if "--list" in argv:
        _say(f"{len(m['clips'])} clips, {_st.total_mb(m):.0f} MB. Licence: {m.get('licence') or 'see the release page'}")
        for c in m["clips"]:
            _say(f"  {c['slug']:<44} {c['bytes'] / 1024 ** 2:6.1f} MB  {', '.join(c.get('tags') or [])}")
        for g in m.get("groups", []):
            _say(f"\nExtra group {g['id']}: {g['title']}, {len(g['clips'])} clips, {sum(c['bytes'] for c in g['clips']) / 1024 ** 2:.0f} MB  (--group {g['id']})")
            for c in g["clips"]:
                _say(f"  {c['slug']:<44} {c['bytes'] / 1024 ** 2:6.1f} MB  {', '.join(c.get('tags') or [])}")
        return 0
    try:
        what = _st.chosen(m, groups, base)
    except ValueError as ex:
        _say(f"{ex}. --list names them.")
        return 1
    _say(f"Downloading up to {len(what)} clips ({sum(c['bytes'] for c in what) / 1024 ** 2:.0f} MB) into {lib / 'clips'} ...")
    try:
        res = _st.install(url, lib, only=only, force="--force" in argv, groups=groups, base=base,
                          progress=lambda slug, i, n: _say(f"  [{i}/{n}] {slug}"))
    except (OSError, ValueError) as ex:
        _say(f"Could not install the starter pack: {ex}")
        return 1
    n = len(res.installed)
    _say(f"Installed {n} clip{'s' if n != 1 else ''}" + (f", {len(res.skipped)} already there" if res.skipped else "") + ".")
    for slug, why in res.failed:
        _say(f"  FAILED {slug}: {why}")
    for slug in res.unknown:
        _say(f"  not in the pack: {slug}")
    if n:
        _say("If Stage is open, press Rescan in the library to see them.")
    return 1 if res.failed else 0


def set_origin(lib, argv):
    """`entheoloom library --set-origin SLUG made|owned|external [--credit TEXT]`: record where a clip came from."""
    from loopkit import library as _lib
    from loopkit import sidecar as _sc
    i = next(i for i, a in enumerate(argv) if a == "--set-origin" or a.startswith("--set-origin="))
    rest = argv[i + 1:]
    if argv[i] == "--set-origin":
        slug, rest = (rest[0] if rest else ""), rest[1:]
    else:
        slug = argv[i].split("=", 1)[1]
    origin = rest[0] if rest else None
    if origin not in _sc.ORIGINS:
        _err(f"Say where the clip is from: made, owned or external (got {origin!r}).")
        _err("  entheoloom library --set-origin SLUG made|owned|external [--credit TEXT]")
        return 2
    try:
        _lib.check_slug(slug)
        side = next(iter(sorted((lib / _lib.CLIPS_DIR / slug).glob("*.loop.json"))), None)
    except (ValueError, OSError):
        side = None
    if side is None:
        _err(f"There is no clip called {slug!r} in {lib}. Run:  entheoloom library")
        return 2
    credit = play_option(argv, "--credit", None)
    try:
        data = _sc.set_origin(_sc.load(side), origin, credit)
        _sc.save(side, data)
    except ValueError as e:
        _err(f"Could not change {slug}: {e}")
        return 2
    cr = data["provenance"].get("credit")
    _say(f"{slug}: origin {origin}" + (f", credit {cr!r}" if cr else ""))
    return 0


def cmd_library(argv):
    lib = Path(play_option(argv, "--library", str(default_library())))
    if _has_option(argv, "--set-origin"):
        return set_origin(lib, argv)
    as_json = "--json" in argv
    if not lib.is_dir():
        if as_json:
            _say(json.dumps(dict(library=str(lib), clips=[], errors=[["", "no such folder"]], warnings=[]), indent=2))
        else:
            _say(f"There is no loop library at {lib}.")
            _say("Make some loops:   entheoloom make metatron --palettes gold,ultraviolet")
            _say("or import a video: entheoloom import path\\to\\video.mp4")
        return 1
    from loopkit import library as _lib
    res = _lib.scan(lib)
    rows = [clip_row(c.slug, c.data) for c in res.clips]
    if as_json:
        _say(json.dumps(dict(library=str(lib), clips=rows, errors=[list(e) for e in res.errors],
                             warnings=[list(w) for w in res.warnings]), indent=2))
        return 0
    if not rows:
        _say(f"No loops in {lib} yet.")
        _say("Make some:  entheoloom make metatron     or     entheoloom import path\\to\\video.mp4")
    else:
        width = max(len(r["name"]) for r in rows)
        _say(f"{len(rows)} loops in {lib}")
        _say(f"  {'name':<{width}}  beats    bpm  size        codec      extras        MB  tags")
        for r in sorted(rows, key=lambda r: r["name"]):
            extras = " ".join(x for x in ("alpha" if r["alpha"] else "", "depth" if r["depth"] else "") if x) or "-"
            bpm = f"{r['bpm']:.0f}" if isinstance(r["bpm"], (int, float)) else "?"
            mb = f"{r['mb']:.1f}" if r["mb"] is not None else "?"
            _say(f"  {r['name']:<{width}}  {str(r['beats'] or '?'):>5}  {bpm:>5}  {r['size']:<10}  {r['codec']:<9}  {extras:<11} {mb:>5}  "
                 + ", ".join(r["tags"]))
        total = sum(r["mb"] or 0 for r in rows)
        _say(f"  {total:.0f} MB in all")
    for title, items in (("could not be read", res.errors), ("warnings", res.warnings)):
        if items:
            _say("")
            _say(f"{len(items)} {title}:" if "--check" in argv else f"{len(items)} {title} (add --check to list them)")
            if "--check" in argv:
                for where, what in items:
                    _say(f"  {where}: {what}")
    return 0


def _version_of(dist):
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


REQUIRED = (("numpy", "numpy"), ("moderngl", "moderngl"), ("glfw", "glfw"), ("PIL", "pillow"),
            ("snappy", "python-snappy"), ("OpenGL", "PyOpenGL"), ("soundcard", "SoundCard"))
OPTIONAL = (("mido", "mido", "MIDI controllers"), ("rtmidi", "python-rtmidi", "MIDI controllers"),
            ("_link", "LinkPython-extern", "Ableton Link (shared tempo)"),
            ("SpoutGL", "SpoutGL", "Spout sources and output (Windows)"), ("cv2", "opencv-python", "cameras as live sources"),
            ("torch", "torch", "cut-outs and depth maps"), ("transformers", "transformers", "cut-outs and depth maps"),
            ("pytest", "pytest", "running the tests"), ("playwright", "playwright", "the panel's browser tests"))


def _has_module(mod):
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def doctor_checks(library):
    """[{name, ok, need: "required" | "optional", detail, fix?}]: what this machine has, checked by trying it."""
    import importlib.util                                                    # noqa: F401  (find_spec)
    rows = []
    v = sys.version_info
    rows.append(dict(name="Python", ok=v[:2] >= (3, 11), need="required", detail=f"{v[0]}.{v[1]}.{v[2]}",
                     fix="EntheoLoom is written for Python 3.11 or newer."))
    for mod, dist in REQUIRED:
        ok = _has_module(mod)
        rows.append(dict(name=mod if mod != "PIL" else "pillow", ok=ok, need="required", detail=_version_of(dist) or ("installed" if ok else "missing"),
                         fix=f"pip install {dist}"))
    for mod, dist, what in OPTIONAL:
        ok = _has_module(mod)
        rows.append(dict(name=mod, ok=ok, need="optional", detail=(_version_of(dist) or "installed") if ok else f"missing: no {what}",
                         fix=f"pip install {dist}"))
    exe = shutil.which("ffmpeg")
    hap, detail = False, "ffmpeg is not on your PATH"
    if exe:
        try:
            out = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=30).stdout
            hap = any(line.split()[1:2] == ["hap"] for line in out.splitlines() if line.strip())
            detail = exe if hap else f"{exe} has no Hap encoder"
        except (OSError, subprocess.SubprocessError) as ex:
            detail = f"{exe} could not be run: {ex}"
    rows.append(dict(name="ffmpeg with Hap", ok=hap, need="required", detail=detail,
                     fix="Install a full ffmpeg build that includes the Hap encoder (the gyan.dev full build does) and put it on your PATH. "
                         "Playing loops works without it; making and importing them does not."))
    ok, detail = False, "moderngl is missing"
    if _has_module("moderngl"):
        try:
            import moderngl
            ctx = moderngl.create_standalone_context(require=330)
            detail = f"{ctx.info.get('GL_RENDERER', '?')} (OpenGL {ctx.info.get('GL_VERSION', '?')})"
            ctx.release()
            ok = True
        except Exception as ex:                                              # noqa: BLE001
            detail = f"no OpenGL 3.3 context: {ex}"
    rows.append(dict(name="OpenGL 3.3", ok=ok, need="required", detail=detail, fix="Update the graphics driver."))
    lib = Path(library)
    n = 0
    if lib.is_dir():
        try:
            from loopkit import library as _lib
            n = len(_lib.scan(lib).clips)
        except Exception:                                                    # noqa: BLE001
            n = 0
    rows.append(dict(name="Loop library", ok=n > 0, need="optional", detail=f"{n} loops in {lib}" if lib.is_dir() else f"no folder at {lib}",
                     fix="entheoloom make metatron --palettes gold,ultraviolet"))
    ok, detail = False, "not found: the Kick, Snare and Hat triggers stay quiet"
    try:
        from stage import audio as _audio
        model = getattr(_audio, "LIVE_ONSET_MODEL", None)
        if model:
            ok, detail = True, "loaded"
    except Exception as ex:                                                  # noqa: BLE001
        detail = f"stage.audio could not be read: {ex}"
    rows.append(dict(name="Drum detector weights", ok=ok, need="optional", detail=detail, fix="See stage/models/README.md."))
    try:
        from stage.audio_input import list_audio_devices
        devs = list_audio_devices()
    except Exception:                                                        # noqa: BLE001
        devs = []
    rows.append(dict(name="Sound capture", ok=bool(devs), need="optional",
                     detail=f"{sum(d['kind'] == 'loopback' for d in devs)} outputs to listen to, {sum(d['kind'] == 'input' for d in devs)} inputs"
                     if devs else "no sound devices found: sound-driven controls stay still",
                     fix="Check the sound devices in Windows, then run: entheoloom devices"))
    return _installed_words(rows) if paths.installed() is not None else rows


def _installed_words(rows):
    """The same checks in the installed program, where nobody runs pip or edits a PATH."""
    parts = {m if m != "PIL" else "pillow" for m, _d in REQUIRED} | {"ffmpeg with Hap", "Python"}
    optional = {m for m, _d, _w in OPTIONAL}
    for r in rows:
        if r["name"] in parts:
            r["fix"] = "Run the EntheoLoom setup file again: it puts missing parts back."
            r["detail"] = "missing" if r["detail"] == "ffmpeg is not on your PATH" else r["detail"]
        elif r["name"] in optional:
            r["fix"] = "Not part of the installed program. Everything else works without it."
        elif r["name"] == "Loop library":
            r["fix"] = "Open EntheoLoom and press Get starter loops."
    return [r for r in rows if r["ok"] or r["name"] not in ("pytest", "playwright")]


def cmd_doctor(argv):
    lib = Path(play_option(argv, "--library", str(default_library())))
    rows = doctor_checks(lib)
    bad = [r for r in rows if not r["ok"] and r["need"] == "required"]
    if "--json" in argv:
        _say(json.dumps(dict(ok=not bad, checks=rows), indent=2))
        return 1 if bad else 0
    width = max(len(r["name"]) for r in rows)
    for r in rows:
        mark = "ok     " if r["ok"] else ("MISSING" if r["need"] == "required" else "absent ")
        need = "" if r["need"] == "required" else " (optional)"
        _say(f"  {mark}  {r['name']:<{width}}  {r['detail']}{need}")
        if not r["ok"] and r.get("fix"):
            _say(f"           {'':<{width}}  -> {r['fix']}")
    _say("")
    _say("Something required is missing: see the arrows above." if bad else "Ready. Start with:  entheoloom")
    return 1 if bad else 0


def cmd_check(argv):
    """The checks before a show, from the command line. 0 good, 3 look, 4 stop, 1 not checked."""
    use = "Say what to check:  entheoloom check picture | flicker FILE | speed | sound FILE | all [--display N] [--camera N] [--state FOLDER]"
    what, rest = (argv[0], list(argv[1:])) if argv else ("", [])
    if what not in ("picture", "flicker", "speed", "sound", "all"):
        _err(use)
        return 2
    if what in ("flicker", "sound") and len(rest) != 1:
        _err(use)
        return 2
    state = Path(play_option(rest, "--state", str(default_state())))
    worst = 0

    def tell(d):
        _say(f"  {d['state'].upper():5s} {d['words']}")
        return dict(good=0, look=3, stop=4).get(d["state"], 1)
    try:
        if what in ("picture", "all"):
            from stage.rig.__main__ import main as rig
            more = [x for k in ("--display", "--camera", "--camera-size") if k in rest for x in (k, play_option(rest, k, ""))]
            from stage.engine import _scan_home
            base = _scan_home(state) / "scan"                                 # the scan that Stage's own check compares with
            base = base if (base / "decode.npz").is_file() else None
            worst = max(worst, rig(["picture", *more, *(["--base", str(base)] if base else [])]))
        if what in ("speed", "all"):
            from stage import speedcheck
            d = speedcheck.run(state, say=lambda t: _say(f"  {t}"))
            for p in d["parts"]:
                _say(f"        {p['words']}")
            worst = max(worst, tell(d))
        if what in ("flicker", "sound"):
            from stage import filecheck
            worst = max(worst, tell(getattr(filecheck, what)(rest[0])))
        if what == "all":
            from stage import filecheck
            found = sorted((state / "recordings").glob("*.mp4"), key=lambda p: p.stat().st_mtime) if (state / "recordings").is_dir() else []
            if found:
                worst = max(worst, tell(filecheck.sound(found[-1])))
            else:
                _say("  NONE  Sound: there is no recording yet.")
            _say("  NONE  Flashing light: from here one file at a time, with  entheoloom check flicker FILE.  The Checks card in Setup looks at every clip of the show.")
    except ValueError as ex:
        _err(str(ex))
        return 1
    return worst


def cmd_devices(argv):
    out = dict(audio=[], displays=[], midi_in=[], midi_out=[])
    try:
        from stage.audio_input import list_audio_devices
        out["audio"] = list_audio_devices()
    except Exception:                                                        # noqa: BLE001
        pass
    try:
        import glfw
        if glfw.init():
            for i, m in enumerate(glfw.get_monitors()):
                mode = glfw.get_video_mode(m)
                name = glfw.get_monitor_name(m)
                out["displays"].append(dict(index=i, name=name.decode() if isinstance(name, bytes) else str(name),
                                            size=f"{mode.size.width}x{mode.size.height}", hz=mode.refresh_rate))
            glfw.terminate()
    except Exception:                                                        # noqa: BLE001
        pass
    try:
        import mido
        out["midi_in"], out["midi_out"] = list(mido.get_input_names()), list(mido.get_output_names())
    except Exception:                                                        # noqa: BLE001
        pass
    if "--json" in argv:
        _say(json.dumps(out, indent=2))
        return 0
    _say("Displays (use the number with  entheoloom --monitor N):")
    for d in out["displays"] or []:
        _say(f"  {d['index']}  {d['name']}  {d['size']} at {d['hz']} Hz")
    if not out["displays"]:
        _say("  none found")
    _say("")
    _say("Sound (pick one in the panel's status row):")
    for d in out["audio"]:
        what = "what this output plays" if d["kind"] == "loopback" else "input"
        _say(f"  {what:<22}  {d['name']}{'  (default)' if d.get('default') else ''}")
    if not out["audio"]:
        _say("  none found")
    _say("")
    _say("MIDI in:  " + (", ".join(out["midi_in"]) or "none"))
    _say("MIDI out: " + (", ".join(out["midi_out"]) or "none"))
    return 0


def cmd_status(argv):
    state = Path(play_option(argv, "--state", str(default_state())))
    run, live = _running(state)
    if "--json" in argv:
        _say(json.dumps(dict(running=live, **{k: v for k, v in (run or {}).items() if k != "url"})))   # never the key
        return 0 if live else 1
    if not live:
        _say("EntheoLoom is not running.")
        return 1
    mins = max(0.0, time.time() - float(run.get("started") or time.time())) / 60.0
    _say(f"EntheoLoom is playing: process {run['pid']}, panel on {run.get('host')} port {run.get('port')}, up {mins:.0f} min.")
    _say("The panel address with its key is printed in the window where it was started.")
    return 0


def cmd_stop(argv):
    state = Path(play_option(argv, "--state", str(default_state())))
    force = "--force" in argv
    run, live = _running(state)
    if not live:
        _say("EntheoLoom is not running.")
        return 0
    pid = run["pid"]
    _ask_to_close(state, pid, force)
    end = time.time() + (5.0 if force else 20.0)
    while time.time() < end and alive(pid):
        time.sleep(0.25)
    _clear_stop(state)
    if alive(pid):
        _say(f"Process {pid} has not closed yet." + ("" if force else " To end it at once:  entheoloom stop --force"))
        return 1
    clear_run(state)
    _say("EntheoLoom stopped.")
    return 0


def _pytest(args):
    return subprocess.run([sys.executable, "-m", "pytest"] + list(args), cwd=str(ROOT)).returncode


def cmd_test(argv):
    argv = list(argv)
    names_a_path = any((ROOT / a.split("::")[0]).exists() or Path(a.split("::")[0]).exists() for a in argv if not a.startswith("-"))
    if names_a_path:
        return _pytest(["-q"] + argv)
    folders = [str(Path("tests") / f) for f in TEST_FOLDERS if (ROOT / "tests" / f).is_dir()]
    return _pytest(["-q"] + folders + argv)


def cmd_version(argv):
    _say(f"EntheoLoom {__version__}")
    _say(f"Python {sys.version.split()[0]} at {sys.executable}")
    _say(f"Installed at {ROOT}")
    info = paths.installed()
    if info is not None:
        _say(f"Setup file {info.get('version', '?')}, built from {info.get('commit', '?')}")
        _say(f"Your loops: {paths.library()}")
        _say(f"Your settings and shows: {paths.state()}")
    return 0


class Command(NamedTuple):
    group: str
    usage: str
    summary: str
    run: Callable
    detail: Optional[str] = None


# ---------------------------------------------------------------- the options of the programs a command wraps
# command -> [(label, module, subcommand)]: whose argparse parser holds the command's options (a "subcommand" that
# starts with "--" is passed to main as its argument list instead, e.g. demo-pilot's --offline path). `help COMMAND` lists
# them from the parser itself, so a new option can never be missing from the help.
TARGETS = {
    "play": [("", "stage.app", None)],
    "mcp": [("", "stage.mcp_server", None)],
    "make": [("", "studio.export", None)],
    "import": [("", "loopkit.ingest", None)],
    "from-recording": [("", "loopkit.from_recording", None)],
    "bake": [("", "stage.bake.cli", None)],
    "lean-pack": [("", "stage.bake.cli", "pack"), ("verify", "stage.bake.cli", "verify-pack")],
    "cutout": [("", "loopkit.cutout_video", None)],
    "depth": [("", "loopkit.depth", None)],
    "preview": [("looks", "studio.sheet", None), ("effects", "stage.render.sheet", None)],
    "bench": [("", "studio.bench", None)],
    "rig": [("", "stage.rig.__main__", None)],
    "isf": [("", "stage.isf_cli", None)],
    "vision": [("", "loopkit.vision", None)],
    "speed-test": [("", "stage.lean.speedtest", None)],
    "drums": [("", "stage.tools.drumeval", None)],
    "soundcheck": [("", "stage.tools.soundcheck", None)],
    "demo-pilot": [("", "stage.demo_pilot", None), ("--offline", "stage.demo_pilot", "--offline")],
    "report-card": [("", "stage.quality", None)],
    "model-bench": [("", "stage.model_bench", None)],
}


def command_target(name):
    return TARGETS.get(name)


class _Parser(Exception):
    def __init__(self, parser):
        super().__init__("parser")
        self.parser = parser


def _capture_parser(module, argv=()):
    """The argparse parser `module.main(argv)` builds, caught as it starts to parse (nothing after that runs), or None."""
    import argparse
    try:
        mod = importlib.import_module(module)
    except Exception:                                                        # noqa: BLE001  an optional package is missing
        return None

    def grab(self, *a, **k):
        raise _Parser(self)
    saved = argparse.ArgumentParser.parse_args, argparse.ArgumentParser.parse_known_args
    old_argv = sys.argv
    argparse.ArgumentParser.parse_args = argparse.ArgumentParser.parse_known_args = grab
    sys.argv = [module]
    try:
        if module == "stage.render.sheet":
            mod.main()
        else:
            mod.main(list(argv))
    except _Parser as p:
        return p.parser
    except BaseException:                                                    # noqa: BLE001
        return None
    finally:
        argparse.ArgumentParser.parse_args, argparse.ArgumentParser.parse_known_args = saved
        sys.argv = old_argv
    return None


def _flags(parser):
    import argparse
    out = []
    for act in parser._actions:
        if act.help == argparse.SUPPRESS or isinstance(act, (argparse._HelpAction, argparse._SubParsersAction)):
            continue
        out += [s for s in act.option_strings if s.startswith("--")]
    return out


def _subparsers(parser):
    import argparse
    for act in parser._actions:
        if isinstance(act, argparse._SubParsersAction):
            return dict(act.choices)
    return {}


def parser_options(name):
    """{label: [--option, ...]} for a command whose options come from argparse parsers ({} when none can be read)."""
    out = {}
    for label, module, sub in TARGETS.get(name, ()):
        argv = [sub] if sub and sub.startswith("--") else []
        sub = None if argv else sub
        p = _capture_parser(module, argv)
        if p is None:
            continue
        subs = _subparsers(p)
        if sub is not None:
            if sub in subs:
                out[label] = _flags(subs[sub])
            continue
        top = _flags(p)
        if top or not subs:
            out[label] = top
        for sname, sp in subs.items():
            out[(label + " " + sname).strip()] = _flags(sp)
    seen = set()
    for label in list(out):                                                  # an option says once where it is first listed
        out[label] = [f for f in out[label] if not (label.startswith("--") and f in seen)]
        seen |= set(out[label])
    return out


def _wrapped(text, width=100, indent="    "):
    lines, line = [], indent
    for word in text.split():
        if len(line) + len(word) + 2 > width and line.strip():
            lines.append(line.rstrip())
            line = indent
        line += word + "  "
    if line.strip():
        lines.append(line.rstrip())
    return lines


def option_lines(name):
    opts = parser_options(name)
    if not opts:
        return []
    out = ["Every option (read from the program itself):"]
    for label, flags in opts.items():
        if not flags:
            continue
        out.append(f"  {label}:" if label else "  options:")
        out += _wrapped(" ".join(flags))
    return out if len(out) > 1 else []


COMMANDS = {
    "play": Command("Perform", "entheoloom [play] [options]", "Start the live program (the default when no command is given).", cmd_play,
                    "Opens the output and prints the address of the control panel. Options, all optional:\n"
                    "  --windowed             output in a window on this screen\n"
                    "  --monitor N            full screen on display N (see: entheoloom devices); remembered for next time\n"
                    "  --library FOLDER       a different loop library\n"
                    "  --state FOLDER         where shows and the autosave are kept\n"
                    "  --program-size WxH     size of the picture that mapping warps onto the projector\n"
                    "  --host 0.0.0.0         let a phone or tablet on the network open the panel\n"
                    "  --port N               panel port (default 8770)\n"
                    "  --headless             headless projector run (--host 0.0.0.0, --no-browser, --no-midi, fullscreen)\n"
                    "  --qr-overlay           show the phone pairing QR on the projector output at start (Q hides it)\n"
                    "  --no-qr                do not print the pairing QR in the terminal\n"
                    "  --lean on|off|auto     Lean Mode for low-power hardware (default: auto, off unless machine is weak)\n"
                    "  --lean-preset NAME     named Lean preset: venue11 (854x480@30fps), lean-generic, or off\n"
                    "  --fps-cap N            hard frame-rate cap (15-60, e.g. 24 or 30 in Lean Mode)\n"
                    "  --allow-audio-input    opt-in to allow mic / USB mixer line-in in Lean Mode (default: off)\n"
                    "  --no-audio  --no-midi  --no-browser\n"
                    "  --flash-limit on|off   the output flash limiter for this run (off unless switched on)\n"
                    "  --tempo-match off|auto|half-double   play clips with a tempo reading against the music's tempo\n"
                    "                         (default off): auto folds the ratio by powers of two into 0.7-1.4x and puts the\n"
                    "                         clip's motion peaks on the beat; needs the tempo known (tap, bpm, MIDI, Link, audio)\n"
                    "                         auto+beatwarp / half-double+beatwarp: play a clip through its beat map so EVERY key\n"
                    "                         point (entheoloom vision) lands on its beat, not just one anchor\n"
                    "                         auto+vision / half-double+vision: where a clip's motion has no confident peak, lock\n"
                    "                         to its strongest vision event instead (import it with --vision-events)\n"
                    "  --flash-limit-auto on|off  also limit while an automatic performer plays (off unless switched on)\n"
                    "  --reactive off|rich    install the multi-band, section-aware reactive effect chain (default off)\n"
                    "  --reactivity 0..2      how hard it moves (default 1.0); uncapped by default. With --flash-limit on (opt-in) its\n"
                    "                         brightness pulse is also held to a quarter of full brightness, at most 3 a second\n"
                    "  --osc-in PORT          listen for OSC for this run\n"
                    "  --local-model NAME     the co-pilot's local model (default: the one `entheoloom model --use` set)\n"
                    "  --session-log on|off   the session log in <state>/sessions/   --session-thumbs  its small pictures\n"
                    "  --output-check on|off  warn when the output looks frozen or black (on, except in Lean Mode)\n"
                    "  --record-seconds N     record N seconds from the start, write the MP4, then exit (not in Lean Mode)\n"
                    "  --link on|off          Ableton Link: share tempo, beat and bar on this network, this run (off unless switched on)\n"
                    "  --spout-out on|off     send the picture to other programs (OBS, Resolume, ...) over Spout, this run\n"
                    "                         (off unless switched on)\n"
                    "  --spout-name NAME      the name they see (default \"EntheoLoom Stage\")\n"
                    "Keys in the output window: B blackout, F freeze, Space GO, Enter GO now, Backspace cancel, 1-0 cue a column,\n"
                    "T tap tempo, H key list. Other names for this command: start, stage.\n"
                    "Control a running show from a terminal, also over SSH: entheoloom ctl."),
    "mcp": Command("Perform", "entheoloom mcp --stage NAME=URL#TOKEN [...]",
                   "Let AI agents see and play Stage over MCP (Model Context Protocol).", _wrap("stage.mcp_server"),
                   "Runs an MCP server (stdio by default) for one or more running Stages. Options:\n"
                   "  --stage NAME=URL#TOKEN  a Stage to control, e.g. main=http://127.0.0.1:8770#TOKEN (repeatable)\n"
                   "  --local --token=TOKEN   the Stage running on this machine (or set ENTHEOLOOM_TOKEN); --state FOLDER\n"
                   "  --fleet NAME=a,b        a named group of stages for broadcasts (repeatable)\n"
                   "  --allow-live NAME       let agents GO and edit LIVE on that stage (default: PREVIEW and NEXT only)\n"
                   "  --allow-safety NAME     let agents use blackout and freeze\n"
                   "  --allow-camera NAME     let agents use camera sources\n"
                   "  --config FILE           stages and fleets as JSON\n"
                   "  --http PORT             streamable HTTP on this computer instead of stdio; every request needs the\n"
                   "                          bearer token printed at start (or --http-token=TOKEN, ENTHEOLOOM_MCP_TOKEN)\n"
                   "  --host ADDR --allow-remote   let other computers reach --http (not encrypted: trusted networks only)\n"
                   "The limits bind what goes through this server: an agent with shell or file access on this computer\n"
                   "could reach the panel directly.\n"
                   "Needs the MCP SDK (pip install mcp). See docs/AGENTS.md."),
    "rig": Command("Perform", "entheoloom rig check|run|status|review|add|stop|devices [options]",
                   "Measure a wall with a webcam and try mappings on it: a one-minute check, then an unattended run.", _wrap("stage.rig.__main__"),
                   "  entheoloom rig check              is everything ready? Says what to fix and saves one photo\n"
                   "  entheoloom rig run --until 06:30  scan and try mappings until then, then black\n"
                   "  entheoloom rig status             what was done, what is best, what nobody has looked at yet\n"
                   "Shows slowly changing stripes and uses the webcam, only after you agree. Add --sim uneven to try it without\n"
                   "either. Needs opencv-python. See docs/RIG.md."),
    "ctl": Command("Perform", "entheoloom ctl list|help ACTION|state|watch|ACTION [--ARG VALUE ...] [--json]",
                   "Control the running live program from a terminal, also over SSH.", cmd_ctl,
                   "Every MCP tool as a command, with the same arguments and refusals (entheoloom ctl list).\n"
                   "It talks to the Stage on this computer only (127.0.0.1) and opens no listener: use SSH from elsewhere.\n"
                   "  entheoloom ctl list                 every action      entheoloom ctl help cue   its arguments\n"
                   "  entheoloom ctl state                the scene as JSON  entheoloom ctl watch [--every 2] [--count N]\n"
                   "  entheoloom ctl cue --column 2       entheoloom ctl set --path layer/0/opacity --value 0.5\n"
                   "By default only PREVIEW and NEXT, as for agents over MCP. More only when asked:\n"
                   "  --allow-live     GO and live edits            --allow-safety   blackout and freeze\n"
                   "  --allow-camera   camera sources               --allow-mapping  object calibration\n"
                   "  --token TOKEN    the panel's key (default: ENTHEOLOOM_TOKEN, else the one in the note entheoloom play\n"
                   "                   keeps in the state folder while the show runs)   --state FOLDER\n"
                   "  --stage http://127.0.0.1:PORT   a Stage started another way (needs the key)\n"
                   "  --json           one JSON answer per command\n"
                   "Exit codes: 0 ok, 1 failed, 2 refused, 3 not running or unreachable, 4 bad arguments.\n"
                   "The flash limiter follows the performer's setting; ctl does not change it."),
    "recordings": Command("Play", "entheoloom recordings [--last N] [--state FOLDER] [--json]",
                          "List the recordings the recorder made, newest first.", cmd_recordings,
                          "The MP4s in <state>/recordings/ (the panel's REC button and --record-seconds write there),\n"
                          "with size and length. Check one with:  entheoloom report-card FILE"),
    "status": Command("Perform", "entheoloom status [--json] [--state FOLDER]", "Say whether the live program is running.", cmd_status),
    "stop": Command("Perform", "entheoloom stop [--force] [--state FOLDER]", "Close the running live program.", cmd_stop,
                    "Asks the program to close the way Ctrl+Break does, so the show is saved. --force ends it at once, with no save."),
    "looks": Command("Make loops", "entheoloom looks [--long] [--json]", "List the Loop Studio looks and colour palettes.", cmd_looks),
    "make": Command("Make loops", "entheoloom make LOOK [options]", "Render seamless loops of a look into the library.", _wrap("studio.export", True),
                    "  --beats 8  --bpm 120          loop length\n"
                    "  --seeds 1,2,3                  one loop per seed (each seed is a different variation)\n"
                    "  --palettes gold,ultraviolet    one loop per palette (see: entheoloom looks)\n"
                    "  --size 1280x720  --fps 30  --alpha  --codec hap|hap_q  --supersample 1|2|3\n"
                    "Example:  entheoloom make metatron --palettes gold,ultraviolet --seeds 1,2"),
    "import": Command("Make loops", "entheoloom import FILE [options]", "Turn a video or image into seamless loops in the library.",
                      _wrap("loopkit.ingest", True),
                      "  --bpm 120  --beats 4,8,16      tempo and the loop lengths to cut. Without --bpm the tempo is read from the\n"
                      "                                 picture's own motion (the clip has no audio) and stored with the clip's\n"
                      "                                 beat phase; a weak reading keeps 120 and a number you give always wins\n"
                      "  --closure auto|crossfade|pingpong|exact    how the ends are joined\n"
                      "  --name NAME  --tag TAG  --max-clips 3  --codec auto|hap|hap_q|hap_alpha\n"
                      "  --vision-events local|agy|both|off  OPT-IN (default off): a vision model labels each clip's key moments\n"
                      "                                 and ties them to the beat grid (see: entheoloom vision). local stays on this\n"
                      "                                 computer; agy and both SEND THE CLIP'S FRAMES to Gemini, so name them only on\n"
                      "                                 footage you own, and add --confirm-external when no person is at the terminal\n"
                      "                                 (a script, an AI agent). A failure never fails the import\n"
                      "  --keep-bpm                     with --vision-events: keep the BPM you entered. By default the key points,\n"
                      "                                 when they fix a tempo clearly, REPLACE it (yours is kept as bpm_entered)\n"
                      "  --full                         keep the whole video as one long, silent clip, no loops cut from it\n"
                      "                                 (--max-seconds S refuses a longer one, --then hold|next says what follows its\n"
                      "                                 end, --seam auto|none joins ends that nearly meet)\n"
                      "  --whole auto|never             a source whose ends already meet stays one whole loop (auto)\n"
                      "Run  entheoloom import --help  for every option."),
    "vision": Command("Make loops", "entheoloom vision CLIP_OR_FOLDER [...] [--backend local|agy|both] [--write | --show | --clear]",
                      "Label a clip's key moments with a vision model (local, Gemini or both); show or clear what is stored.",
                      _wrap("loopkit.vision"),
                      "  --backend local|agy|both  local (default): the local Ollama vision model, nothing leaves this computer.\n"
                      "                        agy: Gemini through the Antigravity CLI. both: run local and agy and store the two\n"
                      "                        results side by side with how well they agree. agy and both SEND THE CLIP'S FRAMES to\n"
                      "                        an external service, so they run only when you name them, per run, and need\n"
                      "                        --confirm-external unless you are at a terminal (a script or AI agent must pass it).\n"
                      "                        Slow to start: allow minutes\n"
                      "  --write               store the result in the clip's additive `vision` field (otherwise it is only shown);\n"
                      "                        run it again on an analysed clip to re-analyse\n"
                      "  --show / --clear      print what is stored (asks no model) / remove it (the beat map too)\n"
                      "  --keep-bpm            the key points normally set the clip's tempo when they fix one clearly (>= 4 usable points,\n"
                      "                        confidence >= 0.7) and REPLACE the entered BPM, which is kept as bpm_entered; this keeps yours\n"
                      "  --restore-bpm         put back the BPM entered at upload\n"
                      "  --beatmap             show the key points on the tempo grid with each one's residual in ms; with --bpm N re-snap\n"
                      "                        on that tempo, --drop FRAME, --add FRAME[:BEAT], --confirm, and --write to store the edit\n"
                      "  --bpm N  --model NAME the beat grid's tempo (default: the clip's own) and the model to ask\n"
                      "Also in the panel (a clip's menu, Key moments...), the control command `vision` and POST /api/library/vision/analyse.\n"
                      "Then play with  --tempo-match auto+vision  to lock a clip's key moment to the music's beat when its\n"
                      "motion has no confident peak. See docs/vision_events.md."),
    "from-recording": Command("Make loops", "entheoloom from-recording FILE [options]", "Cut loops from a recording made by the loop recorder.",
                              _wrap("loopkit.from_recording", True)),
    "bake": Command("Make loops", "entheoloom bake model|fly|morph|chapter|status|decimate|pack|verify-pack [...]",
                    "Bake 3D models, fly worlds, morphs or show chapters into Lean looping clips.",
                    _wrap("stage.bake.cli", True),
                    "  entheoloom bake model NAME [--moves orbit,hero_tilt] [--skins none,slug] [--preset venue11]\n"
                    "  entheoloom bake fly NAME [--axis 0|1|2] [--moves cruise,banked]\n"
                    "  entheoloom bake morph SRC_A SRC_B [--mode roundtrip|ab]\n"
                    "  entheoloom bake chapter SHOW.json [--chapter NAME]\n"
                    "  entheoloom bake decimate IN.glb OUT.glb [--max-triangles 50000] [--max-texture 1024]\n"
                    "  entheoloom bake status\n"
                    "  add --flash-limit to any bake to turn the output flash limiter on (off unless asked; never forced)"),
    "lean-pack": Command("Make loops", "entheoloom lean-pack --out DIR [options] | verify DIR",
                         "Bundle baked clips, decimated models, credits and shows into a Lean target pack.",
                         cmd_lean_pack,
                         "  --clips a,b  --models m1,m2  --shows s.json  --themes t.json\n"
                         "  --preset venue11|lean-generic|hd720  --budget-mb 2048\n"
                         "  --max-triangles N  --max-texture N  (defaults from --preset, e.g. 50000 / 1024 for venue11)\n"
                         "Private items are excluded; non-CC0 and non-commercial assets are flagged with credits.\n"
                         "  entheoloom lean-pack verify DIR     check a pack's list of files and their SHA-256 checksums\n"
                         "Other names for this command: pack."),
    "lean": Command("Make loops", "entheoloom lean status|check [--preset NAME] [--library FOLDER | --pack DIR] [--json]",
                    "Show what Lean Mode allows for the library or a pack: budgets, features, clips.", cmd_lean,
                    "Read-only: the same profile and capability gate Stage uses, without starting it.\n"
                    "  status   the saved Lean setting, the preset's budgets, features ON / DEGRADED / OFF and why, and\n"
                    "           each clip and 3D model: live-ok, baked-only or unavailable, with the reason\n"
                    "  check    the same as pass or fail: exit 1 when something needs baking or the pack does not verify\n"
                    "  --preset venue11|lean-generic   (default: the saved preset, else venue11)\n"
                    "  --library FOLDER   --pack DIR (a lean-pack folder; it is also verified)   --state FOLDER   --json"),
    "cutout": Command("Make loops", "entheoloom cutout CLIP [--at X,Y]", "Cut the subject out of a library clip (needs torch and a GPU).",
                      _wrap("loopkit.cutout_video", True)),
    "depth": Command("Make loops", "entheoloom depth CLIP | --all", "Write depth maps for clips (needs torch and a GPU).", _wrap("loopkit.depth", True)),
    "library": Command("Make loops", "entheoloom library [--check] [--json] [--library FOLDER]", "List the loops in the library.", cmd_library,
                       "  --set-origin SLUG made|owned|external [--credit TEXT]\n"
                       "      record where a clip came from (only made and owned clips go into public starter packs)"),
    "model": Command("Play", "entheoloom model [--check] [--model NAME] [--force] [--list] [--pick NAME] [--use NAME]", "Fetch the co-pilot's local model (optional, about 1.3 GB).",
                     cmd_model,
                     "A small model that runs on this computer and picks among the co-pilot's ideas (CO-PILOT > From: Local model).\n"
                     "Optional: everything else works without it. Needs Ollama (https://ollama.com/download), which this command\n"
                     "never installs. It says the model, its source (Hugging Face), size and licence, then runs `ollama pull`.\n"
                     "Run again, it downloads nothing.\n"
                     "  --check           say whether the model is here, download nothing\n"
                     "  --model NAME      another Ollama model (then start with: entheoloom --local-model NAME)\n"
                     "  --force           download even when disk or memory looks too small\n"
                     "  --list            the measured models: size, licence and what the benchmark said (--json too)\n"
                     "  --pick NAME       fetch one of them, e.g. --pick LFM2-700M (0.47 GB, for weak machines)\n"
                     "  --use NAME        ask this one from the next start: the co-pilot, the Assistant's local model and demo-pilot\n"
                     "                    (kept in the settings in --state FOLDER); --use default goes back"),
    "starter": Command("Make loops", "entheoloom starter [--list] [--only a,b] [--group NAME [--group-only]] [--force]", "Download the free starter loops into the library.",
                       cmd_starter,
                       "About 1 GB of ready-made loops (Loop Studio looks, show recordings and video loops), CC BY-SA 4.0.\n"
                       "Clips already in the library are skipped, so running it again only fetches what is missing.\n"
                       "  --list            show what is in the pack without downloading\n"
                       "  --only a,b        just these clips\n"
                       "  --force           download again over clips you already have\n"
                       "  --group NAME      also an extra group of clips; --group-only: that group alone\n"
                       "  --url URL         another pack's list   --library FOLDER   another library"),
    "isf": Command("Perform", "entheoloom isf [list | check [FILE ...] | starter] [--json]", "ISF shaders: list them, check them, add the free set.",
                   _wrap("stage.isf_cli", True),
                   "Put .fs files (Interactive Shader Format) in the library's isf folder: filters become effects, the rest generators.\n"
                   "  list              what is there, and why a file cannot be used\n"
                   "  check [FILE ...]  compile and draw each one, and time it (exit 1 when one fails)\n"
                   "  starter           copy the bundled free shaders into the library (--list, --only a,b, --force)"),
    "preview": Command("Make loops", "entheoloom preview looks|effects [...]", "Render contact sheets of looks or of every effect.", cmd_preview,
                       "  entheoloom preview looks [LOOK ...] [--palette NAME] [--seed N]\n"
                       "  entheoloom preview effects [--clips a,b,c,d] [--out FOLDER]"),
    "doctor": Command("Set up and check", "entheoloom doctor [--json] [--library FOLDER]", "Check that this machine has everything EntheoLoom needs.", cmd_doctor),
    "check": Command("Set up and check", "entheoloom check picture|flicker FILE|speed|sound FILE|all", "Before a show: is the picture where it belongs, does a clip flash, does the map hold 60, has a recording holes.", cmd_check,
                     "No internet, no AI and no account are needed. The same checks are in the panel under Setup, Checks.\n"
                     "  picture    three still, dim pictures and the webcam: about 12 seconds  (--display N  --camera N)\n"
                     "  flicker    does a clip change its light more than three times a second?\n"
                     "  speed      your map alone, with fairies, with hands, with four layers: about 100 seconds, no window\n"
                     "  sound      holes in the sound of a recording\n"
                     "--camera-size WxH and --state FOLDER work too. With no word after it, `entheoloom check` runs doctor.\n"
                     "Exit 0: good, 3: something to look at, 4: something is wrong, 1: it could not be checked."),
    "devices": Command("Set up and check", "entheoloom devices [--json]", "List displays, sound devices and MIDI ports.", cmd_devices),
    "test": Command("Set up and check", "entheoloom test [pytest options]", "Run the test suite (about 20 minutes in full).", cmd_test,
                    "With no folder named it runs every suite. Examples:\n"
                    "  entheoloom test -k soup\n"
                    "  entheoloom test tests/studio"),
    "tablet": Command("Play and control", "entheoloom tablet [--phone] [ENTHEOLOOM PLAY OPTIONS]", "Start in Lean Mode with the touch page here and the picture on the projector.",
                      cmd_tablet,
                      "For a small tablet with a projector as its second screen: Lean Mode (preset venue11), the picture full screen on the\n"
                      "projector, and a page for one finger on the tablet. An empty library gets three test loops, so it works offline.\n"
                      "  --phone    let a phone in the same network control it too (a code to scan is in the window)\n"
                      "  --library FOLDER   --state FOLDER   and every other option of play"),
    "speed-test": Command("Set up and check", "entheoloom speed-test [--no-questions] [--out FILE]", "Can this small computer play a mapped show in Lean Mode? About ten minutes.",
                          _wrap("stage.lean.speedtest"),
                          "Plays patterns it makes itself with more and more projection mapping, times every picture, and writes one text\n"
                          "file to send back. Asks at the start whether to test the camera too (no, unless you say yes). It keeps its own\n"
                          "temporary library and settings and removes them. Esc or two quick taps on the picture end it.\n"
                          "  --no-questions    part 1 only, nothing to answer\n"
                          "  --quick           a minute, only to see that it runs"),
    "bench": Command("Set up and check", "entheoloom bench [...]", "Time how fast Loop Studio renders on this machine.", _wrap("studio.bench")),
    "drums": Command("Sound tools", "entheoloom drums ...", "Train and score the kick, snare and hat detector.", _wrap("stage.tools.drumeval")),
    "soundcheck": Command("Sound tools", "entheoloom soundcheck ...", "Measure what the sound analysis hears from the laptop's output.",
                          _wrap("stage.tools.soundcheck")),
    "demo-pilot": Command("Play", "entheoloom demo-pilot --clips a,b,c --out FILE [--seconds N] [options]",
                          "Record an unattended, silent demo that a local model drives.", cmd_demo_pilot,
                          "Starts Stage on a free local port with a temporary state folder, lets the local model pick one clip\n"
                          "at a time from a shuffled short list, records the output, stops Stage and checks the file.\n"
                          "Every clip named in --clips must play: the pilot picks one itself (logged as forced) when the model\n"
                          "does not. Required clips are shown with the other layers dimmed. The file has no audio track.\n"
                          "It ends with a report card (see report-card) and fails (exit 1) when any of its checks fails.\n"
                          "  --clips a,b,c      required clips        --extra-clips x,y   more, for variety\n"
                          "  --audio SONG [--bpm N] [--tempo-match auto|half-double]   a soundtrack drives the take (see README); with\n"
                          "                     --tempo-match every clip with a tempo is folded against the song's tempo and phase-locked\n"
                          "  --reactive rich|mv|off   with --audio: the reactive chain (default rich: kick punch and warp, snare split and\n"
                          "                     zoom blur, hat edge sparkle, mids and brightness to colour, loudness and onset density to\n"
                          "                     trails and kaleidoscope, a beat-locked camera, restrained in breakdowns, big on drops)\n"
                          "  --reactivity 0..2  how hard the rich chain moves (default 1.0); with --flash-limit on its flash is also capped\n"
                          "  --seconds N        length (default 120)  --out FILE          the MP4\n"
                          "  --library FOLDER   --model NAME   --focus-opacity 0.25   --layers 2   --seed N   --log FILE\n"
                          "  --force-after N    choices without a missing clip before the pilot plays it itself\n"
                          "The model (default: the one `entheoloom model --use` set) answers with a clip's name; --no-constrained asks\n"
                          "for a number instead. --vision describes each clip from its thumbnail for the menu (--vision-model NAME).\n"
                          "Stage is started with --no-vsync, so a take stays smooth behind other windows.\n"
                          "  --offline          render picture by picture on a fixed clock: smooth on any machine, slower than real time, no\n"
                          "                     window or panel; never beside a running show or in Lean Mode (--fps 30 --size 1280x720)\n"
                          "  --no-audio (default)  --with-audio   --lean off|on (Lean Mode has no recording: 'on' is refused)"),
    "model-bench": Command("Set up and check", "entheoloom model-bench [--models a,b,c] [--scenes N] [--constrained on|off|both]",
                           "Compare local models as the pilot's clip picker on this machine.", _wrap("stage.model_bench"),
                           "Asks each model the demo pilot's question over the same seeded scenes, on the processor with few\n"
                           "threads, and reports valid answers, first-option bias, required-clip picks, latency and memory.\n"
                           "  --models a,b,c     Ollama model names (default: the default model and small candidates)\n"
                           "  --model NAME       one model (repeatable); names: entheoloom model --list\n"
                           "  --scenes N (40)    --constrained on|off|both (both)   --threads 2   --seed N   --out FILE.json"),
    "report-card": Command("Play", "entheoloom report-card FILE [--log PICKS] [--library FOLDER] [--lead-in S]",
                           "Check a recording: repeated and black frames, required clips, how visible each one was.",
                           _wrap("stage.quality"),
                           "Decodes the MP4 small and prints a short card. It fails (exit 1) when over 5% of the frames\n"
                           "repeat, a freeze lasts over 30 frames, leading black lasts over --lead-in seconds (default 1),\n"
                           "over 10% of all the frames or over 3% after the lead-in are black, black lasts over 30 frames,\n"
                           "or under 80% of the frames are measured. With a demo-pilot pick log\n"
                           "(--log, or FILE's .picks.jsonl) it also fails when a required clip did not play, or when a\n"
                           "required clip's frames share under 35% of their colours with its thumbnail (a hidden clip).\n"
                           "Exit 2: the file could not be read. The limits are constants in stage/quality.py."),
    "version": Command("Set up and check", "entheoloom version", "Print the version and where it is installed.", cmd_version),
    "help": Command("Set up and check", "entheoloom help [COMMAND]", "Show this list, or the details of one command.", lambda argv: cmd_help(argv)),
}
ALIASES = {"start": "play", "stage": "play", "run": "play", "ingest": "import", "export": "make", "list": "library", "check": "doctor", "pack": "lean-pack"}


def _named(word, rest=("",)):
    """The command a word means. A command's own name wins over an older short name; `check` is both, and with no word
    after it it still means doctor."""
    if word == "check" and (not rest or rest[0].startswith("--")):
        return "doctor"
    return word if word in COMMANDS else ALIASES.get(word, word)


def cmd_help(argv):
    if argv:
        name = _named(argv[0])
        c = COMMANDS.get(name)
        if c is None:
            _err(f"There is no command called {argv[0]!r}. Run:  entheoloom help")
            return 2
        _say(c.usage)
        _say("  " + c.summary)
        if c.detail:
            _say("")
            _say(c.detail)
        more = option_lines(name)
        if more:
            _say("")
            for line in more:
                _say(line)
        return 0
    _say(f"EntheoLoom {__version__}: a live visual instrument for projection at music events.")
    _say("")
    _say("  entheoloom                  start playing")
    _say("  entheoloom COMMAND ...      one of the commands below")
    _say("  entheoloom help COMMAND     details of one command")
    width = max(len(n) for n in COMMANDS)
    groups = []
    for c in COMMANDS.values():
        if c.group not in groups:
            groups.append(c.group)
    for g in groups:
        _say("")
        _say(g)
        for name, c in COMMANDS.items():
            if c.group == g:
                _say(f"  {name:<{width}}  {c.summary}")
    _say("")
    _say("Loop commands use this project's own library unless you pass --library FOLDER.")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    paths.prepare()                                       # the installed program's folders and ffmpeg; nothing in a checkout
    if not argv:
        return cmd_play([])
    first = argv[0]
    if first in ("-h", "--help"):
        return cmd_help([])
    if first in ("-V", "--version"):
        return cmd_version([])
    if first.startswith("-"):                             # options with no command: they are for play
        return cmd_play(argv)
    name = _named(first, argv[1:])
    c = COMMANDS.get(name)
    if c is None:
        near = difflib.get_close_matches(first, list(COMMANDS) + list(ALIASES), n=1)
        _err(f"There is no command called {first!r}." + (f" Did you mean {near[0]!r}?" if near else ""))
        _err("Run:  entheoloom help")
        return 2
    return c.run(argv[1:])
