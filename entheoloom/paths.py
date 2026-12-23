"""Where the program keeps things.

In a git checkout everything stays in the checkout: `library/`, `stage_state/`. The installed Windows program
(installer/windows) is told apart by one file beside the packages, `installed.json`, which only the build writes. There
the program folder is replaced by every update, so what belongs to the person lives elsewhere:

    %LOCALAPPDATA%\\EntheoLoom\\library    loops, models, ISF shaders
    %LOCALAPPDATA%\\EntheoLoom\\state      settings, shows, recordings, the session log
    %LOCALAPPDATA%\\EntheoLoom\\logs       what the program said while it ran

ENTHEOLOOM_DATA names another folder (the installed program only). In the tablet package `installed.json` says `data`, a folder
beside the program, so it shares nothing with another EntheoLoom on the same computer. `prepare()` also puts the bundled ffmpeg first on
this process's PATH, where every part of the program looks for it; the system's PATH is never changed.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER = "installed.json"


def installed():
    """The build's note {version, commit, ffmpeg} in the installed program, else None (a git checkout)."""
    p = ROOT / MARKER
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def data() -> Path:
    named = os.environ.get("ENTHEOLOOM_DATA")
    if named:
        return Path(named)
    own = (installed() or {}).get("data")                    # the tablet package: beside the program, never in the person's profile
    if isinstance(own, str) and own:
        return (ROOT / own).resolve()
    local = os.environ.get("LOCALAPPDATA")
    return (Path(local) if local else Path.home() / "AppData" / "Local") / "EntheoLoom"


def library() -> Path:
    return ROOT / "library" if installed() is None else data() / "library"


def state() -> Path:
    return ROOT / "stage_state" if installed() is None else data() / "state"


def logs() -> Path:
    return ROOT / "logs" if installed() is None else data() / "logs"


def work() -> Path:
    """Where the contact sheets of `entheoloom preview` go (test_frames/ under it)."""
    return ROOT if installed() is None else data()


def prepare():
    """The installed program: make the person's folders and find the bundled ffmpeg. A checkout: nothing."""
    info = installed()
    if info is None:
        return
    for p in (library(), state(), logs()):
        p.mkdir(parents=True, exist_ok=True)
    rel = info.get("ffmpeg")
    folder = (ROOT / rel).resolve() if isinstance(rel, str) else None
    if folder is not None and folder.is_dir():
        parts = os.environ.get("PATH", "").split(os.pathsep)
        if str(folder) not in parts:
            os.environ["PATH"] = os.pathsep.join([str(folder)] + [p for p in parts if p])
