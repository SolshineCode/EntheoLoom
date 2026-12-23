"""A pytest plugin for the workflow: `pytest -p fixtures_from_full` with FULL_FFMPEG naming a full ffmpeg.exe.

The program runs with the small ffmpeg on the PATH. The tests also use ffmpeg themselves, to make their test videos (test
patterns, ProRes, PNG files), which the small one cannot and need not do: only those calls, made by a test file itself,
go to the full build. What the program calls is counted, so a run that tested nothing would show."""
import os
import subprocess
import sys

FULL = os.environ["FULL_FFMPEG"]
COUNT = dict(program=0, tests=0)
_init = subprocess.Popen.__init__


def _from_a_test():
    f = sys._getframe(2)
    while f and os.path.basename(f.f_code.co_filename) in ("subprocess.py", "conftest.py"):
        f = f.f_back
    return f is not None and "tests" in os.path.normpath(f.f_code.co_filename).split(os.sep)


def _popen(self, args, *a, **kw):
    if isinstance(args, (list, tuple)) and args:
        name = os.path.basename(str(args[0])).lower()
        if name in ("ffmpeg", "ffmpeg.exe", "ffprobe", "ffprobe.exe"):
            mine = _from_a_test()
            COUNT["tests" if mine else "program"] += 1
            if mine:
                args = [os.path.join(os.path.dirname(FULL), name if name.endswith(".exe") else name + ".exe"), *args[1:]]
    _init(self, args, *a, **kw)


subprocess.Popen.__init__ = _popen


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"ffmpeg was started {COUNT['program']} times by the program (small build) and {COUNT['tests']} times by the tests themselves (full build)")
