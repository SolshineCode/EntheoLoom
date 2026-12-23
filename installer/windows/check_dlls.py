"""Does the program bring every DLL it needs? `python check_dlls.py FOLDER`.

Reads the import tables of every .exe, .dll and .pyd under FOLDER and lists the DLLs that are neither there nor part of
Windows itself. A build machine has the Visual C++ runtimes and much else installed, so a program can run there and
still fail on a new PC with "MSVCP140.dll was not found"; this finds that without a new PC. Standard library only.
"""
import struct
import sys
from pathlib import Path

# DLLs that come with every Windows 10 and 11. The Visual C++ runtimes (vcruntime140, msvcp140, ...) are not among them.
WINDOWS = set("""advapi32 authz avicap32 avrt bcrypt bcryptprimitives cabinet cfgmgr32 comctl32 comdlg32 crypt32 cryptbase d2d1 d3d10 d3d10_1 d3d11 d3d12
d3d9 d3dcompiler_47 dbghelp dcomp ddraw dinput8 dnsapi dsound dwmapi dwrite dxgi dxva2 evr fwpuclnt gdi32 gdiplus glu32 hid imm32 iphlpapi
kernel32 kernelbase ksuser mf mfplat mfreadwrite mmdevapi mpr msacm32 msasn1 mscms msi msimg32 msvcrt mswsock ncrypt netapi32 normaliz ntdll ole32
oleacc oleaut32 opengl32 pdh powrprof propsys psapi rpcrt4 rstrtmgr secur32 setupapi shcore shell32 shlwapi synchronization ucrtbase user32
userenv usp10 uxtheme version wevtapi win32u winhttp wininet winmm winspool.drv wintrust wldap32 ws2_32 wtsapi32""".split())


def imports(path):
    """The DLL names a PE file asks for (its import and delay-import tables), in lower case; none for anything else."""
    data = Path(path).read_bytes()
    try:
        if data[:2] != b"MZ":
            return set()
        pe = struct.unpack_from("<I", data, 0x3C)[0]
        if data[pe:pe + 4] != b"PE\0\0":
            return set()
        nsec, optsize = struct.unpack_from("<H", data, pe + 6)[0], struct.unpack_from("<H", data, pe + 20)[0]
        opt = pe + 24
        dirs = opt + (112 if struct.unpack_from("<H", data, opt)[0] == 0x20B else 96)
        ndirs = struct.unpack_from("<I", data, dirs - 4)[0]
        secs = [struct.unpack_from("<IIII", data, opt + optsize + 40 * i + 8) for i in range(nsec)]   # vsize, vaddr, rsize, raw

        def at(rva):
            for vsize, vaddr, rsize, raw in secs:
                if vaddr <= rva < vaddr + max(vsize, rsize):
                    return raw + rva - vaddr
            raise ValueError("an address outside the file")

        names = set()
        for index, size, field in ((1, 20, 12), (13, 32, 4)):             # imports; delay imports
            rva = struct.unpack_from("<I", data, dirs + 8 * index)[0] if index < ndirs else 0
            pos = at(rva) if rva else None
            while pos is not None:
                name = struct.unpack_from("<I", data, pos + field)[0]
                if not name:
                    break
                start = at(name)
                names.add(data[start:data.index(b"\0", start)].decode("ascii", "replace").lower())
                pos += size
        return names
    except (struct.error, ValueError) as ex:
        raise ValueError(f"{path}: {ex}") from None


def is_windows(name):
    return name.startswith(("api-ms-win-", "ext-ms-")) or name in WINDOWS or name.rsplit(".", 1)[0] in WINDOWS


def missing(folder):
    """[(file, DLL)] that would not be found. A DLL counts as there when it lies anywhere in the folder: the packages
    add their own folders to the search path."""
    files = [p for p in Path(folder).rglob("*") if p.suffix.lower() in (".exe", ".dll", ".pyd") and p.is_file()]
    here = {p.name.lower() for p in files}
    return [(str(p.relative_to(folder)), n) for p in sorted(files) for n in sorted(imports(p)) if n not in here and not is_windows(n)]


def main(argv):
    gone = missing(argv[0])
    for f, n in gone:
        print(f"MISSING  {n}  needed by {f}")
    print("Every DLL is there." if not gone else f"{len(gone)} missing.")
    return 1 if gone else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
