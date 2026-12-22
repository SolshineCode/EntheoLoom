"""Whether the panel opens its first steps screen by itself (stage/panel/welcome.js).

It does on a new installation only: no loops, models or shaders in the library, and no settings, show or mapping saved.
The app asks before anything is opened, because a running Stage writes its settings within seconds; so the next start is
never "new" any more. In between, a reload of the page shows the screen again until it was finished or skipped. It can
always be opened by hand (the ? button). Nothing is stored for it.
"""
from pathlib import Path

ADDED = ("clips", "models", "isf")                                # folders of the library a person fills
SAVED = ("settings.json", "autosave.json", "mapping.json")


def _any_in(folder):
    try:
        return next(Path(folder).iterdir(), None) is not None
    except OSError:
        return False


def is_new(library_root, state_dir):
    lib, state = Path(library_root), Path(state_dir)
    return not (any(_any_in(lib / f) for f in ADDED) or any((state / f).exists() for f in SAVED) or _any_in(state / "shows"))


class Welcome:
    def __init__(self, new):
        self.pending = bool(new)

    def done(self):
        self.pending = False
