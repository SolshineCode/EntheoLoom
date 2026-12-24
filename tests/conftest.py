"""No test may open a window on the computer that runs it. A run of the tests once filled a screen with file manager
windows; this makes every way of opening one do nothing, for every test."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

try:                                       # as in the program, where stage.decode.cache comes first: whichever test file is collected first must not decide it
    import OpenGL
    OpenGL.ERROR_CHECKING = OpenGL.ERROR_LOGGING = False
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[1]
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


# ---------------------------------------------------------------- tests that need a real graphics card
_renderer = None


def renderer():
    """The name of what draws here ("" without OpenGL), asked once, in a process of its own: a context made here could
    get in the way of the ones the tests make."""
    global _renderer
    if _renderer is None:
        code = "import moderngl; print(moderngl.create_standalone_context(require=330).info['GL_RENDERER'])"
        try:
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
            _renderer = r.stdout.strip() if r.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            _renderer = ""
    return _renderer


def software(name):
    sys.path.insert(0, str(ROOT))
    try:
        from stage.lean.bench import is_software_renderer
    finally:
        sys.path.remove(str(ROOT))
    return is_software_renderer(name)


def pytest_runtest_setup(item):
    """`@pytest.mark.real_card("why")`: skipped where OpenGL is a program and not a card. CONTRIBUTING.md lists these tests."""
    mark = item.get_closest_marker("real_card")
    if mark is not None and software(renderer()):
        pytest.skip(f"needs a real graphics card, this is {renderer()}: {mark.args[0]}")
