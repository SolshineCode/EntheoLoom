"""One small file that only the person running this program may read: the note of a running show, which holds the panel's
key (entheoloom.cli).

`write()` makes a new file that is closed to everybody else from its first moment, fills it and moves it over the old
one, so nobody can read it half written or in the time between. On Windows the file gets its own access list (this
person's account and the system, nothing taken over from the folder); elsewhere it is mode 0600. It says False, and leaves
no file with the text behind, where that cannot be done: a memory stick formatted as FAT keeps no rights, for example.
An administrator of the computer can always get at a file; no program can prevent that.
"""
import os
import time
from pathlib import Path

PART = ".part"                    # what the new file is called until it is complete
_REPLACE_TRIES = 25               # Windows will not replace a file another program is reading at this moment


def write(path, text) -> bool:
    """True when `path` now holds `text` and only this person can read it."""
    path = Path(path)
    part = path.with_name(path.name + PART)
    try:
        part.unlink(missing_ok=True)
        fd = _open_windows(part) if os.name == "nt" else _open_posix(part)
        if fd is None:
            return False
        with os.fdopen(fd, "wb") as f:
            f.write(text.encode("utf-8"))
        for i in range(_REPLACE_TRIES):
            try:
                os.replace(part, path)
                return True
            except PermissionError:
                if i == _REPLACE_TRIES - 1:
                    raise
                time.sleep(0.02)
    except Exception:                                     # noqa: BLE001  the caller only needs to know that it is not there
        pass
    finally:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
    return False


def _open_posix(part):
    fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    if os.fstat(fd).st_mode & 0o077:                      # a file system without rights of its own
        os.close(fd)
        return None
    return fd


def _open_windows(part):
    """A file descriptor of a new file with its own access list, or None on a drive that keeps none."""
    import ctypes
    import msvcrt
    from ctypes import wintypes as w
    kernel, adv = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("advapi32", use_last_error=True)
    kernel.GetCurrentProcess.restype = w.HANDLE
    kernel.CloseHandle.argtypes = [w.HANDLE]
    kernel.LocalFree.argtypes = [w.LPVOID]
    kernel.GetVolumePathNameW.argtypes = [w.LPCWSTR, w.LPWSTR, w.DWORD]
    kernel.GetVolumeInformationW.argtypes = [w.LPCWSTR, w.LPWSTR, w.DWORD, w.LPDWORD, w.LPDWORD, w.LPDWORD, w.LPWSTR, w.DWORD]
    adv.OpenProcessToken.argtypes = [w.HANDLE, w.DWORD, ctypes.POINTER(w.HANDLE)]
    adv.GetTokenInformation.argtypes = [w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD, w.LPDWORD]
    adv.ConvertSidToStringSidW.argtypes = [w.LPVOID, ctypes.POINTER(w.LPVOID)]
    adv.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [w.LPCWSTR, w.DWORD, ctypes.POINTER(w.LPVOID), w.LPDWORD]

    class Attributes(ctypes.Structure):
        _fields_ = [("size", w.DWORD), ("descriptor", w.LPVOID), ("inherit", w.BOOL)]

    kernel.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, ctypes.POINTER(Attributes), w.DWORD, w.DWORD, w.HANDLE]
    kernel.CreateFileW.restype = w.HANDLE

    def must(ok):
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())

    root, flags = ctypes.create_unicode_buffer(1024), w.DWORD()
    must(kernel.GetVolumePathNameW(str(part.resolve()), root, len(root)))
    must(kernel.GetVolumeInformationW(root.value, None, 0, None, None, ctypes.byref(flags), None, 0))
    if not flags.value & 0x8:                             # FILE_PERSISTENT_ACLS: without it an access list is dropped silently
        return None
    token = w.HANDLE()
    must(adv.OpenProcessToken(kernel.GetCurrentProcess(), 0x8, ctypes.byref(token)))               # TOKEN_QUERY
    try:
        need = w.DWORD()
        adv.GetTokenInformation(token, 1, None, 0, ctypes.byref(need))                             # TokenUser
        user = ctypes.create_string_buffer(need.value)
        must(adv.GetTokenInformation(token, 1, user, need, ctypes.byref(need)))
    finally:
        kernel.CloseHandle(token)
    words = w.LPVOID()
    must(adv.ConvertSidToStringSidW(ctypes.cast(user, ctypes.POINTER(w.LPVOID))[0], ctypes.byref(words)))
    try:
        sid = ctypes.wstring_at(words.value)
    finally:
        kernel.LocalFree(words)
    rights = w.LPVOID()
    must(adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(f"D:P(A;;FA;;;{sid})(A;;FA;;;SY)", 1, ctypes.byref(rights), None))
    try:
        given = Attributes(ctypes.sizeof(Attributes), rights, False)
        handle = kernel.CreateFileW(str(part), 0x40000000, 0, ctypes.byref(given), 1, 0x80, None)  # GENERIC_WRITE, CREATE_NEW
        must(handle != w.HANDLE(-1).value)
    finally:
        kernel.LocalFree(rights)
    return msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY)
