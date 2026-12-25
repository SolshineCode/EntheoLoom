"""What a small computer is and how hard it works, for the speed test: memory, processor load and clock, Windows version, names
of the chips. Nothing personal is read: no user, computer or network name, no file name.

Everything here answers None (or leaves the entry out) where a system does not say; nothing raises."""
import ctypes
import os
import platform
import sys
import time


class _Memory(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [(k, ctypes.c_size_t) for k in (
        "peak", "now", "a", "b", "c", "d", "page", "page_peak")]


def _memory():
    if sys.platform != "win32":
        try:
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
            with open("/proc/self/statm", encoding="ascii") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20, peak
        except (ImportError, OSError, ValueError, IndexError):
            return None, None
    try:
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Memory), ctypes.c_uint32]
        m = _Memory(cb=ctypes.sizeof(_Memory))
        if not k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(m), m.cb):
            return None, None
        return m.now / 2 ** 20, m.peak / 2 ** 20
    except (OSError, AttributeError):
        return None, None


def rss_mb():
    """Memory this program uses now."""
    return _memory()[0]


def peak_mb():
    """The most it used since it started."""
    return _memory()[1]


class Load:
    """Processor use since the last question, 0..1 of all cores: this program's, and the whole computer's."""

    def __init__(self):
        self.cores = max(1, os.cpu_count() or 1)
        self.last = self._read()

    def _read(self):
        idle = total = None
        if sys.platform == "win32":
            try:
                v = (ctypes.c_uint64 * 3)()
                size = ctypes.sizeof(ctypes.c_uint64)
                base = ctypes.addressof(v)
                if ctypes.WinDLL("kernel32").GetSystemTimes(*(ctypes.c_void_p(base + i * size) for i in range(3))):
                    idle, total = v[0], v[1] + v[2]                 # kernel time holds the idle time too
            except (OSError, AttributeError):
                pass
        return time.perf_counter(), time.process_time(), idle, total

    def ask(self):
        a, b = self.last, self._read()
        self.last = b
        mine = (b[1] - a[1]) / max(b[0] - a[0], 1e-6) / self.cores
        whole = 1.0 - (b[2] - a[2]) / (b[3] - a[3]) if None not in (a[2], b[2]) and b[3] > a[3] else None
        return mine, whole


def power():
    """"mains", "battery, 63 %" or "unknown"."""
    if sys.platform != "win32":
        return "unknown"
    try:
        s = (ctypes.c_ubyte * 12)()
        if not ctypes.WinDLL("kernel32").GetSystemPowerStatus(ctypes.byref(s)):
            return "unknown"
        return "mains" if s[0] == 1 else f"battery, {s[2]} %" if s[0] == 0 and s[2] <= 100 else "unknown"
    except (OSError, AttributeError):
        return "unknown"


def _registry(path, name):
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as k:
            return str(winreg.QueryValueEx(k, name)[0]).strip()
    except (ImportError, OSError):
        return None


def facts():
    """Processor, memory, Windows, model of the computer (its maker's name for it, the same for every unit)."""
    from .bench import system_memory_mb
    v = platform.version() if sys.platform == "win32" else platform.system()
    return dict(cpu=_registry(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString") or platform.machine(), cores=os.cpu_count(),
                ram_mb=system_memory_mb(), windows=v, model=_registry(r"HARDWARE\DESCRIPTION\System\BIOS", "SystemProductName"), power=power(),
                python=platform.python_version())
