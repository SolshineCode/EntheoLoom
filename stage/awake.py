"""Keep the display and the computer awake while a show is on screen.

Windows counts only keyboard, mouse and touch as activity, so a full-screen show that nobody touches reaches the screen
timeout; on a Modern Standby laptop the whole machine then slows down under the show. This asks Windows, as video players
do, not to do that for as long as the request is held. Nothing is changed in the power settings. The request belongs to
the calling thread and ends with it. Other systems: nothing happens."""
import ctypes
import sys

_CONTINUOUS, _SYSTEM, _DISPLAY = 0x80000000, 0x1, 0x2


def _windows(flags):
    fn = ctypes.windll.kernel32.SetThreadExecutionState
    fn.argtypes, fn.restype = [ctypes.c_uint32], ctypes.c_uint32
    return fn(flags)


def keep_awake(api=None):
    """Ask for the display and the system to stay on; returns the function that withdraws the request. Never raises."""
    api = api or (_windows if sys.platform == "win32" else None)

    def ask(flags):
        if api is None:
            return
        try:
            api(flags)
        except Exception:                    # noqa: BLE001 - a show never stops because Windows said no
            pass

    ask(_CONTINUOUS | _SYSTEM | _DISPLAY)
    return lambda: ask(_CONTINUOUS)
