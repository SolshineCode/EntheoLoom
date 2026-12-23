"""Keep the display and the computer awake while a show is on screen.

Windows counts only keyboard, mouse and touch as activity, so a full-screen show that nobody touches reaches the screen
timeout; on a Modern Standby laptop the whole machine then slows down under the show. This asks Windows, as video players
do, not to do that for as long as the request is held. Nothing is changed in the power settings. The request belongs to
the calling thread and ends with it. Other systems: nothing happens."""
import ctypes
import sys
import time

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


# ---------------------------------------------------------------------------------------------- is the screen usable now?

def _session_locked():
    """True while Windows shows the lock screen in this session. Asks only."""
    w = ctypes.windll.wtsapi32
    w.WTSQuerySessionInformationW.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32)]
    w.WTSFreeMemory.argtypes = [ctypes.c_void_p]
    buf, n = ctypes.c_void_p(), ctypes.c_uint32()
    if not w.WTSQuerySessionInformationW(None, 0xFFFFFFFF, 25, ctypes.byref(buf), ctypes.byref(n)):        # this session, WTSSessionInfoEx
        return False
    try:
        level, _, _, _, flags = ctypes.cast(buf, ctypes.POINTER(ctypes.c_int32 * 5)).contents               # level, padding, id, state, flags
        return level == 1 and flags == 0                      # 0 locked, 1 not, -1 not known
    finally:
        w.WTSFreeMemory(buf)


def _display_off():
    """True while Windows has switched the displays off. Asks only."""
    got = []
    proto = ctypes.WINFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p)

    def said(_, kind, setting):
        if setting:
            got.append(ctypes.cast(setting + 20, ctypes.POINTER(ctypes.c_uint32))[0])          # after the GUID and the length
        return 0
    fn = proto(said)

    class Params(ctypes.Structure):
        _fields_ = [("callback", proto), ("context", ctypes.c_void_p)]
    guid = (ctypes.c_ubyte * 16)(0x56, 0x95, 0xe6, 0x6f, 0x4a, 0x70, 0xa0, 0x47, 0x8f, 0x24, 0xc2, 0x8d, 0x93, 0x6f, 0xda, 0x47)      # the console display's state
    p, handle, dll = Params(fn, None), ctypes.c_void_p(), ctypes.windll.powrprof
    dll.PowerSettingRegisterNotification.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    dll.PowerSettingUnregisterNotification.argtypes = [ctypes.c_void_p]
    if dll.PowerSettingRegisterNotification(guid, 2, ctypes.byref(p), ctypes.byref(handle)):
        return False
    end = time.monotonic() + 0.3                              # Windows tells the state as it is, at once
    while not got and time.monotonic() < end:
        time.sleep(0.005)
    dll.PowerSettingUnregisterNotification(handle)
    return bool(got) and got[-1] == 0


def screen_trouble(locked=None, off=None):
    """Why nothing Stage shows can be seen on any screen right now, in plain words with what to do; "" when all is well or it
    cannot be told. Windows also slows a window's pictures to a few a second in both cases."""
    if sys.platform != "win32" and locked is None:
        return ""
    try:
        if (locked or _session_locked)():
            return "Windows is locked, so the projector shows the lock screen. Unlock the computer, and do not lock it while this runs"
        if (off or _display_off)():
            return "Windows has switched the screens off. Press a key, and turn screen switching off in Windows' power settings for tonight"
    except Exception:                        # noqa: BLE001 - not being able to ask is no reason to stop
        pass
    return ""
