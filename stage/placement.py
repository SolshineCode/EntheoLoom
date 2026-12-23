"""Choosing the screen for the picture while Stage runs: the `output_place` command and its part of the live packet.

A choice is a trial. The main window moves at once, and it goes back by itself after TRY_S seconds unless the person
says keep, the way Windows does it for a new screen resolution: a picture that lands on the wrong screen, or over the
panel, can never lock anyone out. Only `keep` is remembered for the next start (the `monitor` setting, and output 1 of
the `outputs` setting when there is one), so --monitor and --windowed keep their meaning.

    {cmd: "output_place", op: "look"}                note which screen the person's own window (the panel) is on
    {cmd: "output_place", op: "identify"}            a big number on every screen for a few seconds (stage.identify)
    {cmd: "output_place", op: "try", display: 1}     the picture full screen on that display; null: in a window
    {cmd: "output_place", op: "keep"} / {op: "back"} settle the trial

Everything here runs on the render thread. The window does the moving (GlfwWindow.place).
"""
import math
import os
import subprocess
import sys
import time

from .mapping.multiout import find_remembered

TRY_S = 20
OPS = ("look", "identify", "try", "keep", "back")


def spawn_identify():
    """The numbers, in a process of their own."""
    from entheoloom import paths
    return subprocess.Popen([sys.executable, "-m", "stage.identify"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, cwd=str(paths.ROOT), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def shows_the_panel(title):
    """True for the title of a browser window whose page is the panel (its <title>, then the browser's own name)."""
    return title.startswith("Stage \u00b7 EntheoLoom")


def foreground_display(infos):
    """Index in `infos` of the display the panel is on: where the active window is, when its title says that it shows the
    panel. Else None (another program is in front, or the panel is on a phone). Windows only."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class Info(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("monitor", wintypes.RECT), ("work", wintypes.RECT), ("flags", wintypes.DWORD)]
        u = ctypes.WinDLL("user32")
        u.GetForegroundWindow.restype = wintypes.HWND
        u.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        u.MonitorFromWindow.argtypes, u.MonitorFromWindow.restype = [wintypes.HWND, wintypes.DWORD], wintypes.HMONITOR
        u.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(Info)]
        win = u.GetForegroundWindow()
        if not win:
            return None
        title = ctypes.create_unicode_buffer(200)
        u.GetWindowTextW(win, title, 200)
        if not shows_the_panel(title.value):
            return None
        mon = u.MonitorFromWindow(win, 0)
        info = Info(size=ctypes.sizeof(Info))
        if not mon or not u.GetMonitorInfoW(mon, ctypes.byref(info)):
            return None
        at = (info.monitor.left, info.monitor.top)
        return next((i for i, d in enumerate(infos) if (d[3], d[4]) == at), None)
    except (OSError, AttributeError, ValueError):
        return None


class Placer:
    """`window` has displays(), on_display(), geometry() and place(index or None, geometry); `control` is the engine's
    OutputsControl. `on_moved(display name or None)` is told after every move."""

    def __init__(self, window, control, settings, now=time.monotonic, spawn=spawn_identify, panel_on=foreground_display, on_moved=None, busy=None,
                 dark=lambda: False):
        self.window, self.control, self.settings = window, control, settings
        self._now, self._spawn, self._panel_on, self._on_moved = now, spawn, panel_on, on_moved
        self._dark = dark                        # fn() -> True in BLACKOUT: then nothing may light up any screen
        self._busy = busy                        # fn() -> True while a wall scan shows its patterns in the window
        self._infos = window.displays()
        window.on_displays(self._changed)
        self._dirty = False
        self._panel = None                       # the display (name, w, h, x, y) the panel is on, once asked for
        self._trial = None                       # {display, until, before: (display or None, geometry or None)}
        self._went_back = None                   # the display of a trial that ran out, until the next command
        self._numbers = None                     # the running stage.identify process

    def _changed(self):
        self._dirty = True

    # ---- the command
    def command(self, c):
        bad = [k for k in c if k not in ("cmd", "op", "display", "g", "target", "adjust")]
        if bad:
            raise ValueError(f"output_place: unknown field {str(bad[0])[:32]!r}")
        op = c.get("op")
        if op not in OPS:
            raise ValueError("output_place needs op: " + ", ".join(OPS))
        self._refresh()
        if op == "look":
            i = self._panel_on(self._infos)
            self._panel = self._infos[i] if i is not None else self._panel
        elif op == "identify":
            self._identify()
        elif op == "try":
            self._try(c)
        elif self._trial is None:
            raise ValueError("no screen is being tried")
        elif op == "keep":
            self._keep()
        else:
            self._back()
        return None

    def _identify(self):
        if self._dark():
            raise ValueError("BLACKOUT is on, so every screen stays dark. Press RESTORE first, then show the numbers")
        if self._numbers is not None and self._numbers.poll() is None:
            return
        try:
            self._numbers = self._spawn()
        except OSError:
            raise ValueError("the numbers could not be shown on the screens") from None

    def _try(self, c):
        if "display" not in c:
            raise ValueError("output_place try needs display: a number, or null for a window")
        i = c["display"]
        if i is not None and (isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(self._infos)):
            raise ValueError(f"display must be 0..{len(self._infos) - 1}, or null for a window")
        taken = getattr(self.window, "taken", None)
        if i is not None and taken is not None and self._infos[i] in {tuple(d) for d in taken()}:
            raise ValueError("another output window already uses that screen")
        if self._busy is not None and self._busy():
            raise ValueError("a webcam scan is using the picture: wait until it is done, or cancel it in Mapping")
        self._went_back = None
        here = self.window.on_display()
        before = self._trial["before"] if self._trial else (here, self.window.geometry())
        if (here is None and i is None) or (here is not None and i is not None and here == self._infos[i]):
            self._trial = dict(display=i, until=math.inf, before=before)
            self._keep()                                      # it is there already: nothing to try
            return
        self._move(i, None)
        self._trial = dict(display=i, until=self._now() + TRY_S, before=before)

    def _move(self, i, geometry):
        self.window.place(i, geometry)
        if self._on_moved is not None:
            self._on_moved(self._infos[i][0] if i is not None else None)

    def _keep(self):
        self._trial = self._went_back = None
        here = self.window.on_display()
        i = self._infos.index(here) if here in self._infos else None
        choice = None if i is None else dict(index=i, name=here[0], w=here[1], h=here[2])
        if self.settings is not None:
            self.settings.update(monitor=choice)
        if i is None:
            self.control.remember_main(None, "windowed")
        else:
            twins = sum(d[0].lower() == here[0].lower() for d in self._infos) > 1
            self.control.remember_main(i if twins or not here[0] else here[0], "fullscreen")

    def _back(self):
        display, geometry = self._trial["before"]
        self._trial = None
        i = None
        if display is not None:
            i = self._infos.index(display) if display in self._infos else find_remembered(self._infos, display)
        self._move(i, geometry)

    # ---- every frame
    def _refresh(self):
        if self._dirty:
            self._dirty = False
            self._infos = self.window.displays()

    def service(self):
        if self._dirty:
            self._refresh()
        if self._numbers is not None:
            if self._dark() and self._numbers.poll() is None:
                self._numbers.kill()                          # BLACKOUT has no exceptions: the numbers go at once
                self._numbers = None
            elif self._numbers.poll() is not None:
                self._numbers = None
        if self._trial is not None and self._now() >= self._trial["until"]:
            tried = self._trial["display"]
            self._back()
            self._went_back = -1 if tried is None else tried

    def _index(self, info):
        return self._infos.index(info) if info in self._infos else None

    def packet(self):
        t = self._trial
        return dict(displays=[dict(index=i, name=d[0], w=d[1], h=d[2], x=d[3], y=d[4]) for i, d in enumerate(self._infos)],
                    on=self._index(self.window.on_display()), panel=self._index(self._panel),
                    trying=dict(display=t["display"], left_s=max(0, math.ceil(t["until"] - self._now()))) if t else None,
                    went_back=self._went_back, identifying=self._numbers is not None)
