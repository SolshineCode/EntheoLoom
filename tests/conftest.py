"""No test may open a window on the computer that runs it. A run of the tests once filled a screen with file manager
windows; this makes every way of opening one do nothing, for every test."""
import os
import subprocess

import pytest

try:                                       # as in the program, where stage.decode.cache comes first: whichever test file is collected first must not decide it
    import OpenGL
    OpenGL.ERROR_CHECKING = OpenGL.ERROR_LOGGING = False
except ImportError:
    pass

_OPENERS = ("explorer", "explorer.exe", "xdg-open", "open", "nautilus")


@pytest.fixture(autouse=True)
def no_windows(monkeypatch):
    opened = []
    real = subprocess.Popen.__init__

    def guarded(self, args, *a, **kw):
        first = args[0] if isinstance(args, (list, tuple)) and args else args
        if os.path.basename(str(first)).lower() in _OPENERS:
            opened.append(list(args) if isinstance(args, (list, tuple)) else [args])
            args = [os.sys.executable, "-c", ""]
        real(self, args, *a, **kw)

    monkeypatch.setattr(os, "startfile", lambda path, *a, **kw: opened.append([path]), raising=False)
    monkeypatch.setattr(subprocess.Popen, "__init__", guarded)
    yield opened
