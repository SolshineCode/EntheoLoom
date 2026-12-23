"""What the installed program's Start menu entry runs (`pythonw -m entheoloom.launcher`).

It starts `entheoloom play` with a hidden console, writes what the program says to a log file, and waits. Nothing is
shown unless something is wrong; then one message box says what, in everyday words, with one thing to do. Started again
while Stage plays, it opens the control panel instead of a second Stage. `--stop` closes a running Stage (which saves
the show first). Any other option is passed on to `entheoloom play`.
"""
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

from . import paths

TITLE = "EntheoLoom"
ALREADY = "is already playing"
GRAPHICS = ("could not open the output window", "window system (glfw)", "requested opengl version", "no opengl", "wgl:")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def child_env(base=None):
    """This process's environment without another Python's settings, which would break the bundled one."""
    env = {k: v for k, v in (os.environ if base is None else base).items() if k.upper() not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
    env.update(PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    return env


def explain(text, log):
    low = text.lower()
    if any(s in low for s in GRAPHICS):
        return ("EntheoLoom could not start its picture. The graphics driver of this computer is missing or too old "
                "(EntheoLoom needs OpenGL 3.3).\n\nWhat to do: install the newest graphics driver from the maker of your "
                "graphics card (NVIDIA, AMD or Intel) or of your laptop, restart the computer, and open EntheoLoom again.")
    return ("EntheoLoom stopped because of a problem. Your shows and loops are safe.\n\nWhat to do: open EntheoLoom again. "
            f"If it happens again, send this file to whoever helps you with it:\n{log}")


class Env:
    """The outside world (tests use their own)."""

    def state(self):
        return paths.state()

    def logs(self):
        return paths.logs()

    def running(self):
        from . import cli
        run, live = cli._running(self.state())
        return run if live else None

    def say(self, text, problem=True):
        if os.name == "nt" and not os.environ.get("ENTHEOLOOM_NO_DIALOGS"):
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text, TITLE, (0x30 if problem else 0x40) | 0x10000)   # icon | to the front
        else:
            print(text, flush=True)

    def open(self, url):
        webbrowser.open(url)

    def stop(self):
        from . import cli
        return cli.cmd_stop([])

    def play(self, argv, log):
        exe = Path(sys.executable)
        console = exe.with_name("python.exe")                  # its console is hidden, and every helper it starts shares it
        exe = console if exe.name.lower() == "pythonw.exe" and console.is_file() else exe
        return subprocess.run([str(exe), "-m", "entheoloom", "play", *argv], stdin=subprocess.DEVNULL, stdout=log,
                              stderr=subprocess.STDOUT, env=child_env(), cwd=str(paths.ROOT), creationflags=NO_WINDOW).returncode


def _open_log(folder):
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "stage.log"
    if log.exists():
        try:
            os.replace(log, folder / "stage.previous.log")
        except OSError:                                        # still open in another Stage: write beside it
            log = folder / f"stage.{os.getpid()}.log"
    return log


def _note(folder, text):
    """What was said, kept beside the program's own log."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "launcher.log").write_text(text + "\n", encoding="utf-8")
    except OSError:
        pass


def main(argv=None, env=None):
    argv, env = list(sys.argv[1:] if argv is None else argv), env or Env()

    def say(text, problem=True):
        _note(env.logs(), text)
        env.say(text, problem)

    run = env.running()
    if "--stop" in argv:
        if run is None:
            say("EntheoLoom is not running.", False)
            return 0
        code = env.stop()
        say("EntheoLoom has closed. Your show is saved." if code == 0 else
            "EntheoLoom has not closed yet. Wait a moment, then try again.", code != 0)
        return code
    if run is not None:
        url = run.get("url")
        if isinstance(url, str) and url.startswith("http://"):
            env.open(url)
        else:
            say("EntheoLoom is already starting. Its control panel opens in your browser in a moment.", False)
        return 0
    path = _open_log(env.logs())
    with open(path, "wb") as log:
        code = env.play(argv, log)
    if code == 0:
        return 0
    try:
        text = path.read_text(encoding="utf-8", errors="replace")[-20000:]
    except OSError:
        text = ""
    if ALREADY in text:
        say("EntheoLoom is already open. Its control panel is in your browser.", False)
        return 0
    say(explain(text, path))
    return code


if __name__ == "__main__":
    paths.prepare()
    raise SystemExit(main())
