"""`entheoloom tablet`: the start options for a small tablet with a projector as its second screen."""
import sys
from pathlib import Path


def projector():
    """The number of the projector's screen, or None when only one screen is connected."""
    try:
        import glfw

        from .. import app
        if not glfw.init():
            return None
        infos = app._glfw_infos(glfw)
        return app.pick_headless_monitor(infos) if len(infos) > 1 else None
    except Exception:                                            # noqa: BLE001  Stage itself says what is wrong with the display
        return None


def options(argv, library, say=print, find=projector):
    """The person's own options first; ours fill in what they left out. An empty library gets three test loops."""
    def has(name):
        return any(a == name or a.startswith(name + "=") for a in argv)
    out = [a for a in argv if a != "--phone"]
    for name, value in (("--lean", "on"), ("--lean-preset", "venue11")):
        if not has(name):
            out += [name, value]
    out += [n for n in ("--touch",) if not has(n)]       # MIDI is not running in Lean Mode; Play along starts it when it is asked for
    if "--phone" in argv and not has("--host"):
        out += ["--host", "0.0.0.0"]
    if not (has("--monitor") or has("--windowed") or has("--hidden") or has("--headless")):
        n = find()
        out += ["--windowed"] if n is None else ["--monitor", str(n)]
        say("The picture goes to the projector." if n is not None else
            "Only one screen is connected. The picture opens in a window; the touch page says how to get it onto the projector.")
    clips = Path(library) / "clips"
    try:
        empty = not clips.is_dir() or next(clips.iterdir(), None) is None
    except OSError:
        empty = False
    if empty:
        from . import patterns
        say("Making three test loops, once...")
        try:
            patterns.make_library(library, count=96)
        except (OSError, MemoryError) as ex:
            print(f"The test loops could not be made ({type(ex).__name__}).", file=sys.stderr)
    return out
