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
import time
from pathlib import Path
from typing import Callable, NamedTuple, Optional

from . import __version__

ROOT = Path(__file__).resolve().parents[1]
RUN_FILE = "entheoloom.run.json"
STOP_FILE = "entheoloom.stop"
TOKEN_FILE = "entheoloom.token"               # the panel token of the running show, for `entheoloom ctl` on this machine
TEST_FOLDERS = ("stage", "loopkit", "studio", "entheoloom")


def default_library() -> Path:
    return ROOT / "library"


def default_state() -> Path:
    return ROOT / "stage_state"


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


def write_run(state, port, host, started=None):
    state = Path(state)
    state.mkdir(parents=True, exist_ok=True)
    try:
        port = int(port)                                  # a number, whether it came from the command line or the server
    except (TypeError, ValueError):
        pass
    note = dict(pid=os.getpid(), port=port, host=host, started=time.time() if started is None else started)
    (state / RUN_FILE).write_text(json.dumps(note), encoding="utf-8")


def _note_bound_port(state, host):
    """Stage may bind another port than the one asked for (taken, or --port 0). Wrap its start_server so the run note
    is written again with the port the panel really has. Returns a function that takes the wrap off."""
    app = importlib.import_module("stage.app")
    real = getattr(app, "start_server", None)
    if real is None:
        return lambda: None

    def start_server(*a, **k):
        rotated = k.get("on_token_rotated")

        def on_rotated(srv):                              # a new token (phone pairing reset): ctl must use the new one
            write_token(state, getattr(srv, "token", ""))
            if rotated is not None:
                rotated(srv)
        if "on_token_rotated" in k:
            k["on_token_rotated"] = on_rotated
        srv = real(*a, **k)
        try:
            old = read_run(state) or {}
            write_run(state, port=srv.port, host=host, started=old.get("started"))
            if getattr(srv, "token", None):
                write_token(state, srv.token)
        except Exception:                                 # noqa: BLE001  the note is a convenience: never stop the show for it
            pass
        return srv
    app.start_server = start_server
    return lambda: setattr(app, "start_server", real)


def clear_run(state):
    for name in (RUN_FILE, TOKEN_FILE):
        try:
            (Path(state) / name).unlink()
        except OSError:
            pass


def write_token(state, token):
    """Leave the panel token where `entheoloom ctl` on this computer finds it (removed again when the show ends).
    Anyone who can read the state folder can then control the show, as anyone who can read the terminal could."""
    path = Path(state) / TOKEN_FILE
    try:
        path.write_text(str(token), encoding="utf-8")
        if os.name != "nt":
            os.chmod(path, 0o600)
    except OSError:
        pass


def read_token(state):
    try:
        return (Path(state) / TOKEN_FILE).read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _task_image(pid):
    """Windows: the image name of a running pid ("python.exe"), or "" when no such process."""
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=15).stdout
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
        subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], capture_output=True, text=True, timeout=30)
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


def cmd_lean_pack(argv):
    argv = list(argv)
    if argv and argv[0] == "verify":                      # entheoloom lean-pack verify DIR  (as: bake verify-pack DIR)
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
    """`entheoloom model --use NAME|default`: the local model the co-pilot and the demo pilot ask when none is named
    (the `local_model` setting in the state folder). Downloads nothing."""
    from . import model_setup as _ms
    from stage import localmodel as _lm
    from stage.settings import Settings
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
    if "--list" in argv:
        _say(f"{len(m['clips'])} clips, {_st.total_mb(m):.0f} MB. Licence: {m.get('licence') or 'see the release page'}")
        for c in m["clips"]:
            _say(f"  {c['slug']:<44} {c['bytes'] / 1024 ** 2:6.1f} MB  {', '.join(c.get('tags') or [])}")
        return 0
    _say(f"Downloading up to {len(m['clips'])} clips ({_st.total_mb(m):.0f} MB) into {lib / 'clips'} ...")
    try:
        res = _st.install(url, lib, only=only, force="--force" in argv,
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


REQUIRED = (("numpy", "numpy"), ("moderngl", "moderngl"), ("glfw", "glfw"), ("PIL", "pillow"), ("av", "av"),
            ("snappy", "python-snappy"), ("OpenGL", "PyOpenGL"), ("soundcard", "SoundCard"))
OPTIONAL = (("mido", "mido", "MIDI controllers"), ("rtmidi", "python-rtmidi", "MIDI controllers"),
            ("SpoutGL", "SpoutGL", "Spout sources (Windows)"), ("cv2", "opencv-python", "cameras as live sources"),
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
    return rows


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
        _say(json.dumps(dict(running=live, **(run or {}))))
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
                    "                         Lean Mode turns off recording, MIDI, the co-pilot's local model, senses,\n"
                    "                         cameras, microphones and extra outputs (see: entheoloom lean status)\n"
                    "  --no-audio  --no-midi  --no-browser\n"
                    "  --flash-limit on|off   the output flash limiter for this run (off unless switched on)\n"
                    "  --osc-in PORT          listen for OSC for this run\n"
                    "  --local-model NAME     the co-pilot's local model (default: entheoloom model --use, else the default)\n"
                    "  --anchor-agent on|off  let the claude command line place morph anchors unasked (default off)\n"
                    "  --session-log on|off   the session log in <state>/sessions/   --session-thumbs  its small pictures\n"
                    "  --output-check on|off  warn when the output looks frozen or black (on, except in Lean Mode)\n"
                    "  --record-seconds N     record N seconds from the start, write the MP4, then exit (not in Lean Mode)\n"
                    "  --size WxH  --vram MB  window size; graphics memory for clips (default 1200)\n"
                    "  --no-vsync             do not wait for the screen (demo-pilot starts Stage this way)\n"
                    "Tests only: --hidden (no window), --frames N (run N frames and exit).\n"
                    "Keys in the output window: B blackout, F freeze, Space GO, Enter GO now, Backspace cancel, 1-0 cue a column,\n"
                    "T tap tempo, H key list. Other names for this command: start, stage.\n"
                    "Drive a running show from a terminal (or over SSH): entheoloom ctl."),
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
                   "  --token TOKEN    the panel token (default: ENTHEOLOOM_TOKEN, else the one entheoloom play left in\n"
                   "                   the state folder)          --state FOLDER   --stage http://127.0.0.1:PORT\n"
                   "  --json           one JSON answer per command\n"
                   "Exit codes: 0 ok, 1 failed, 2 refused, 3 not running or unreachable, 4 bad arguments.\n"
                   "The flash limiter follows the performer's setting; ctl does not change it."),
    "recordings": Command("Record and check", "entheoloom recordings [--last N] [--state FOLDER] [--json]",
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
                      "  --bpm 120  --beats 4,8,16      tempo and the loop lengths to cut\n"
                      "  --closure auto|crossfade|pingpong|exact    how the ends are joined\n"
                      "  --name NAME  --tag TAG  --max-clips 3  --codec auto|hap|hap_q|hap_alpha\n"
                      "  --whole auto|never  keep a source whose ends already meet as one whole-length loop (auto)\n"
                      "Long clips:  entheoloom import FILE --full   keeps the whole video as one silent clip (no beat loops)\n"
                      "  --max-seconds S    refuse a longer video   --seam auto|none   a short crossfade where the ends nearly meet\n"
                      "  --then hold|next   when the ends do not meet: after one pass, hold the last frame or go to the next clip\n"
                      "  Long clips play to their end before the Full show, autopilot or an agent (also ctl) replaces them\n"
                      "  (CLIP OPTIONS: Play to end); a layer can be marked Stable. A launch by hand is never held.\n"
                      "Run  entheoloom import --help  for every option."),
    "from-recording": Command("Make loops", "entheoloom from-recording FILE [options]", "Cut loops from a recording made by the loop recorder.",
                              _wrap("loopkit.from_recording", True)),
    "bake": Command("Lean Mode", "entheoloom bake model|fly|morph|chapter|status|decimate|pack|verify-pack [...]",
                    "Bake 3D models, fly worlds, morphs or show chapters into Lean looping clips.",
                    _wrap("stage.bake.cli", True),
                    "  entheoloom bake model NAME [--moves orbit,hero_tilt] [--skins none,slug] [--preset venue11]\n"
                    "  entheoloom bake fly NAME [--axis 0|1|2] [--moves cruise,banked]\n"
                    "  entheoloom bake morph SRC_A SRC_B [--mode roundtrip|ab]\n"
                    "  entheoloom bake chapter SHOW.json [--chapter NAME]\n"
                    "  entheoloom bake decimate IN.glb OUT.glb [--max-triangles 50000] [--max-texture 1024]\n"
                    "  entheoloom bake pack --out DIR [...]     (the same as: entheoloom lean-pack)\n"
                    "  entheoloom bake verify-pack DIR          (the same as: entheoloom lean-pack verify DIR)\n"
                    "  entheoloom bake status\n"
                    "Common: --preset venue11|lean-generic|hd720  --size WxH  --fps N  --beats N  --bpm N  --codec NAME\n"
                    "  --licence ID  --credit TEXT  --origin made|owned|external  --private  --enqueue-only  --json"),
    "lean-pack": Command("Lean Mode", "entheoloom lean-pack --out DIR [options] | verify DIR",
                         "Bundle baked clips, decimated models, credits and shows into a Lean target pack.",
                         cmd_lean_pack,
                         "  --clips a,b  --models m1,m2  --shows s.json  --themes t.json\n"
                         "  --preset venue11|lean-generic|hd720  --budget-mb 2048\n"
                         "  --max-triangles N  --max-texture N  (defaults from --preset, e.g. 50000 / 1024 for venue11)\n"
                         "Private items are excluded; non-CC0 and non-commercial assets are flagged with credits.\n"
                         "  entheoloom lean-pack verify DIR     check a pack's manifest and SHA-256 checksums\n"
                         "Copy the pack to the Lean machine and play it with:  entheoloom --library DIR\\library --lean on\n"
                         "Other names for this command: pack."),
    "lean": Command("Lean Mode", "entheoloom lean status|check [--preset NAME] [--library FOLDER | --pack DIR] [--json]",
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
    "model": Command("Set up and check", "entheoloom model [--check] [--model NAME] [--force] [--list] [--pick NAME] [--use NAME]",
                     "Fetch the co-pilot's local model (optional, about 1.3 GB).",
                     cmd_model,
                     "A small model that runs on this computer and picks among the co-pilot's ideas (CO-PILOT > From: Local model).\n"
                     "Optional: everything else works without it. Needs Ollama (https://ollama.com/download), which this command\n"
                     "never installs. It says the model, its source (Hugging Face), size and licence, then runs `ollama pull`.\n"
                     "Run again, it downloads nothing.\n"
                     "  --check           say whether the model is here, download nothing\n"
                     "  --model NAME      another Ollama model (then start with: entheoloom --local-model NAME)\n"
                     "  --force           download even when disk or memory looks too small\n"
                     "  --list            the documented candidates: size, licence and the model-bench verdict (--json too)\n"
                     "  --pick NAME       fetch a candidate by name, e.g. --pick LFM2-700M (0.47 GB, for Lean machines)\n"
                     "  --use NAME        make it the co-pilot's and demo-pilot's model from the next start\n"
                     "                    (the local_model setting in --state FOLDER); --use default goes back\n"
                     "The default model does not change."),
    "starter": Command("Make loops", "entheoloom starter [--list] [--only a,b] [--force] [--library FOLDER] [--url URL]", "Download the free starter loops into the library.",
                       cmd_starter,
                       "About 1 GB of ready-made loops (Loop Studio looks, show recordings and video loops), CC BY-SA 4.0.\n"
                       "Clips already in the library are skipped, so running it again only fetches what is missing.\n"
                       "  --list            show what is in the pack without downloading\n"
                       "  --only a,b        just these clips\n"
                       "  --force           download again over clips you already have\n"
                       "  --url URL         another pack's manifest (default: the project's release)"),
    "preview": Command("Make loops", "entheoloom preview looks|effects [...]", "Render contact sheets of looks or of every effect.", cmd_preview,
                       "  entheoloom preview looks [LOOK ...] [--palette NAME] [--seed N]\n"
                       "  entheoloom preview effects [--clips a,b,c,d] [--out FOLDER]"),
    "doctor": Command("Set up and check", "entheoloom doctor [--library FOLDER] [--json]", "Check that this machine has everything EntheoLoom needs.", cmd_doctor),
    "devices": Command("Set up and check", "entheoloom devices [--json]", "List displays, sound devices and MIDI ports.", cmd_devices),
    "test": Command("Set up and check", "entheoloom test [pytest options]", "Run the test suite (about 20 minutes in full).", cmd_test,
                    "With no folder named it runs every suite. Examples:\n"
                    "  entheoloom test -k soup\n"
                    "  entheoloom test tests/studio"),
    "bench": Command("Set up and check", "entheoloom bench [...]", "Time how fast Loop Studio renders on this machine.", _wrap("studio.bench")),
    "drums": Command("Sound tools", "entheoloom drums ...", "Train and score the kick, snare and hat detector.", _wrap("stage.tools.drumeval")),
    "soundcheck": Command("Sound tools", "entheoloom soundcheck ...", "Measure what the sound analysis hears from the laptop's output.",
                          _wrap("stage.tools.soundcheck")),
    "demo-pilot": Command("Record and check", "entheoloom demo-pilot --clips a,b,c --out FILE [--seconds N] [--offline] [options]",
                          "Record an unattended, silent demo that a local model drives.", cmd_demo_pilot,
                          "Starts Stage on a free local port with a temporary state folder, lets the local model pick one clip\n"
                          "at a time from a shuffled short list, records the output, stops Stage and checks the file.\n"
                          "Every clip named in --clips must play: the pilot picks one itself (logged as forced) when the model\n"
                          "does not. Required clips are shown with the other layers dimmed. The file has no audio track.\n"
                          "It ends with a report card (see report-card) and fails (exit 1) when any of its checks fails.\n"
                          "  --clips a,b,c      required clips        --extra-clips x,y   more, for variety\n"
                          "  --seconds N        length (default 120)  --out FILE          the MP4\n"
                          "  --library FOLDER   --model NAME   --focus-opacity 0.25   --layers 2   --seed N   --log FILE\n"
                          "  --force-after N    ticks before the pilot plays a missing required clip itself\n"
                          "  --no-audio (default)  --with-audio   --lean off|on (Lean Mode has no recording: 'on' is refused)\n"
                          "The model (default: entheoloom model --use, else the default) answers with a clip name held to\n"
                          "the list by a JSON schema; --no-constrained asks for a number in plain text instead.\n"
                          "  --vision           describe each clip once from its thumbnail (cached beside it) for the menu\n"
                          "  --vision-model NAME  the model that reads the pictures (default: the default model)\n"
                          "Needs Ollama and the model (entheoloom model). Stage is started with --no-vsync so the take stays\n"
                          "smooth when its window is behind others; it still needs 30 fps here or it stops.\n"
                          "  --offline          render frame by frame on a fixed clock instead: smooth on any machine, slower\n"
                          "                     than real time, silent, no window, panel or sound; refused while a live Stage\n"
                          "                     plays (--state FOLDER), with --lean on or --with-audio. Extra: --fps 30 --size 1280x720"),
    "report-card": Command("Record and check", "entheoloom report-card FILE [--log PICKS] [--library FOLDER] [--lead-in S]",
                           "Check a recording: repeated and black frames, required clips, how visible each one was.",
                           _wrap("stage.quality"),
                           "Decodes the MP4 small and prints a short card. It fails (exit 1) when over 5% of the frames\n"
                           "repeat, a freeze lasts over 30 frames, over 3% of the frames are black or black lasts over 30\n"
                           "frames (leading black up to --lead-in seconds, default 3, is left out). With a demo-pilot pick log\n"
                           "(--log, or FILE's .picks.jsonl) it also fails when a required clip did not play, or when a\n"
                           "required clip's frames share under 35% of their colours with its thumbnail (a hidden clip).\n"
                           "Exit 2: the file could not be read. The limits are constants in stage/quality.py."),
    "model-bench": Command("Set up and check", "entheoloom model-bench [--models a,b,c] [--scenes N] [--constrained on|off|both]",
                           "Compare local models as the pilot's clip picker on this machine.", _wrap("stage.model_bench"),
                           "Asks each model the demo pilot's question over the same seeded scenes, on the processor with few\n"
                           "threads, and reports valid answers, first-option bias, required-clip picks, latency and memory.\n"
                           "  --models a,b,c     Ollama model names (default: the default model and small candidates)\n"
                           "  --model NAME       one model (repeatable); names as in: entheoloom model --list\n"
                           "  --scenes N (40)    --constrained on|off|both (both)   --threads 2   --seed N   --out FILE.json\n"
                           "Needs Ollama and the models. Results of the laptop run: docs/research/model_bench/README.md."),
    "version": Command("Set up and check", "entheoloom version", "Print the version and where it is installed.", cmd_version),
    "help": Command("Set up and check", "entheoloom help [COMMAND]", "Show this list, or the details of one command.", lambda argv: cmd_help(argv)),
}
GROUPS = ("Perform", "Make loops", "Lean Mode", "Record and check", "Set up and check", "Sound tools")
# Commands that read their own options by hand, and the helpers that read more of them (the help test reads both).
HELPERS = {"library": (set_origin,), "model": (use_model,)}
ALIASES = {"start": "play", "stage": "play", "run": "play", "ingest": "import", "export": "make", "list": "library", "check": "doctor", "pack": "lean-pack"}


def cmd_help(argv):
    if argv:
        name = ALIASES.get(argv[0], argv[0])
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
    groups = list(GROUPS) + [c.group for c in COMMANDS.values() if c.group not in GROUPS]
    groups = list(dict.fromkeys(groups))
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
    if not argv:
        return cmd_play([])
    first = argv[0]
    if first in ("-h", "--help"):
        return cmd_help([])
    if first in ("-V", "--version"):
        return cmd_version([])
    if first.startswith("-"):                             # options with no command: they are for play
        return cmd_play(argv)
    name = ALIASES.get(first, first)
    c = COMMANDS.get(name)
    if c is None:
        near = difflib.get_close_matches(first, list(COMMANDS) + list(ALIASES), n=1)
        _err(f"There is no command called {first!r}." + (f" Did you mean {near[0]!r}?" if near else ""))
        _err("Run:  entheoloom help")
        return 2
    return c.run(argv[1:])


def _late_helpers():
    from . import lean_tools as _lt
    HELPERS["lean"] = (_lt.report, _lt.main, _lt._preset_name)
    from . import ctl as _ctl
    HELPERS["ctl"] = (_ctl.main, _ctl.split_globals, _ctl.connect, _ctl.cmd_watch)


try:
    _late_helpers()
except Exception:                                                            # noqa: BLE001  the help test reads them
    pass
