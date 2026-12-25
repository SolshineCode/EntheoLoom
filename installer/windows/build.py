"""Builds the Windows installer: `python installer/windows/build.py --ffmpeg FOLDER [--out FOLDER]`, on Windows, in a
git checkout. --ffmpeg is what ffmpeg/build.sh made (bin/ and licences/); the workflow makes it in a job of its own.

It is meant for GitHub Actions (.github/workflows/windows-installer.yml); nothing it does is needed to run EntheoLoom
from a checkout. Everything it downloads is named in pins.json and requirements.lock with its SHA-256, and a file that
does not match ends the build. What lands in the installed folder:

    python/        CPython (python-build-standalone) with the packages of requirements.lock
    ffmpeg/bin/    ffmpeg and ffprobe with their libraries, our own small build
    app/           this program, as committed, plus installed.json (see entheoloom/paths.py) and models/camera/, the hand model of Live hands
    licences/      the licence texts of all of it
    entheoloom.cmd, entheoloom.ico
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import check_dlls  # noqa: E402

PARTS = ("entheoloom", "stage", "studio", "loopkit")                  # the program's own folders
FILES = ("LICENSE", "NOTICE.md", "THIRD_PARTY_NOTICES.md", "README.md")
# parts of Python the program never uses: Tk, the tests, the installers of packages
DROP = ("tcl", "include", "libs", "Scripts", "DLLs/_tkinter.pyd", "DLLs/tcl86t.dll", "DLLs/tk86t.dll", "DLLs/zlib1.dll", "Lib/tkinter", "Lib/idlelib",
        "Lib/turtledemo", "Lib/turtle.py", "Lib/ensurepip", "Lib/lib2to3", "Lib/test", "Lib/venv", "Lib/site-packages/OpenGL/DLLS")
# OpenCV's own FFmpeg is only for video files; EntheoLoom gives OpenCV webcams (DirectShow) and nothing else
DROP_FILES = ("Lib/site-packages/cv2/opencv_videoio_ffmpeg*.dll",)
PIP_TOOLS = ("pip", "setuptools", "pkg_resources", "_distutils_hack", "distutils-precedence.pth")


def say(text):
    print(f"[build] {text}", flush=True)


def fetch(pin, folder):
    """The pinned file, checked against its SHA-256."""
    if not pin["url"].startswith("https://"):
        raise SystemExit(f"not https: {pin['url']}")
    path = folder / pin["url"].rsplit("/", 1)[1]
    say(f"downloading {pin['url']}")
    with urllib.request.urlopen(pin["url"], timeout=120) as r, open(path, "wb") as f:
        shutil.copyfileobj(r, f)
    with open(path, "rb") as f:
        got = hashlib.sha256()
        for piece in iter(lambda: f.read(1 << 20), b""):
            got.update(piece)
    if got.hexdigest() != pin["sha256"]:
        raise SystemExit(f"{path.name}: the SHA-256 is {got.hexdigest()}, not the pinned {pin['sha256']}")
    return path


def put_python(archive, prog):
    with tarfile.open(archive) as t:
        t.extractall(prog, filter="data")                            # one folder, python/
    exe = prog / "python" / "python.exe"
    subprocess.run([str(exe), "-I", "-m", "pip", "install", "--no-input", "--disable-pip-version-check", "--no-deps", "--only-binary", ":all:",
                    "--require-hashes", "--no-compile", "-r", str(HERE / "requirements.lock")], check=True)
    return exe


def put_ffmpeg(built, prog, licences):
    """Our own ffmpeg, but only when it was made from exactly the sources that sources.json names now."""
    said = (built / "licences" / "README.txt").read_text(encoding="utf-8")
    for row in json.loads((HERE / "sources.json").read_text(encoding="utf-8")):
        if f"{row['sha256']}  {row['file']}" not in said:
            raise SystemExit(f"{built} was not built from {row['file']}: build ffmpeg again")
    shutil.copytree(built / "bin", prog / "ffmpeg" / "bin")
    shutil.copytree(built / "licences", licences / "ffmpeg")
    first = subprocess.run([str(prog / "ffmpeg" / "bin" / "ffmpeg.exe"), "-version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    return first.split()[2]


def put_app(prog, note):
    names = subprocess.run(["git", "ls-files", "-z", "--", *PARTS, *FILES], cwd=str(ROOT), capture_output=True, check=True).stdout.decode().split("\0")
    for name in filter(None, names):
        dest = prog / "app" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    (prog / "app" / "installed.json").write_text(json.dumps(note, indent=1), encoding="utf-8")
    (prog / "python" / "Lib" / "site-packages" / "entheoloom.pth").write_text("..\\..\\..\\app\n", encoding="ascii")
    shutil.copyfile(HERE / "entheoloom.cmd", prog / "entheoloom.cmd")


def put_hand_model(pin, prog, downloads, licences):
    """The one model file of Live hands, where stage.livehands.model looks for it, with its licence. It is fetched here so that the installed program needs no further step."""
    shutil.copyfile(fetch(pin, downloads), _made(prog / "app" / "models" / "camera" / "hand_landmarker.task"))
    shutil.copyfile(HERE / "licences" / "hand-landmarker.txt", _made(licences / "hand-landmarker" / "LICENSE.txt"))


def put_licences(prog, licences):
    """Every package's own licence files. A package without one ends the build, unless its text is in licences/ here."""
    shutil.copyfile(prog / "python" / "LICENSE.txt", _made(licences / "python" / "LICENSE.txt"))
    for name in ("LICENSE", "NOTICE.md", "THIRD_PARTY_NOTICES.md"):
        shutil.copyfile(ROOT / name, _made(licences / ("EntheoLoom-" + name + ("" if "." in name else ".txt"))))
    site = prog / "python" / "Lib" / "site-packages"
    versions = {}
    for info in sorted(site.glob("*.dist-info")):
        name, version = info.name[:-len(".dist-info")].rsplit("-", 1)
        if name in PIP_TOOLS:
            continue
        versions[name] = version
        texts = [p for p in info.rglob("*") if p.is_file() and re.match(r"(licen[cs]e|copying|notice|authors)", p.name, re.I)]
        own = HERE / "licences" / f"{name}.txt"
        own = own if own.is_file() else next((p for p in (HERE / "licences").glob("*.txt") if p.stem.lower() == name.lower()), None)
        if not any(re.match(r"(licen[cs]e|copying)", p.name, re.I) for p in texts) and own is None:
            raise SystemExit(f"{name} {version} brings no licence text: put one in installer/windows/licences/{name}.txt")
        for p in texts:
            rel = p.relative_to(info)
            shutil.copyfile(p, _made(licences / name / Path(*[x for x in rel.parts if x != "licenses"])))
        if own is not None:
            shutil.copyfile(own, _made(licences / name / own.name))
    return versions


def _made(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def tidy(prog, exe):
    py = prog / "python"
    # rtmidi asks for MSVCP140.dll, which a new PC may not have. numpy brings Microsoft's redistributable copy.
    runtime = next((py / "Lib" / "site-packages" / "numpy.libs").glob("msvcp140-*.dll"))
    shutil.copyfile(runtime, py / "msvcp140.dll")
    subprocess.run([str(exe), "-I", "-c", "import sys; from PIL import Image; Image.open(sys.argv[1]).convert('RGBA').save(sys.argv[2], "
                    "sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64)])", str(ROOT / "stage" / "panel" / "logo-96.png"), str(prog / "entheoloom.ico")], check=True)
    for name in DROP:
        p = py / name
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    for pattern in DROP_FILES:
        for p in py.glob(pattern):
            p.unlink()
    site = py / "Lib" / "site-packages"
    for name in PIP_TOOLS:
        for p in [site / name, *site.glob(name + "-*.dist-info")]:
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
    for p in list(prog.rglob("__pycache__")):
        shutil.rmtree(p)
    # compiled once here, so the first start is quick; "unchecked": the times of the files do not matter
    subprocess.run([str(exe), "-I", "-m", "compileall", "-q", "-j", "0", "--invalidation-mode", "unchecked-hash", "-x", r"[\\/]lib2to3[\\/]|bad_|cv2[\\/]typing",
                    str(py / "Lib"), str(prog / "app")], check=False, stdout=subprocess.DEVNULL)


def tablet_zip(prog, note, out):
    """The same program as a zip for a small tablet: unpack and start, nothing is installed. Its library and settings stay beside it
    (`data` in installed.json), so an EntheoLoom that is already on the computer is not touched."""
    top = "EntheoLoom-Tablet"
    path = out / f"EntheoLoom-Tablet-{note['version']}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted((HERE / "tablet").rglob("*")):
            if p.is_file():
                z.write(p, f"{top}/{p.relative_to(HERE / 'tablet').as_posix()}")
        for p in sorted(prog.rglob("*")):
            rel = p.relative_to(prog).as_posix()
            if p.is_file() and rel != "app/installed.json":
                z.write(p, f"{top}/program/{rel}")
        z.writestr(f"{top}/program/app/installed.json", json.dumps(dict(note, data="../../my files"), indent=1))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / (path.name + ".sha256")).write_text(f"{digest}  {path.name}\n", encoding="ascii")
    say(f"{path.name}: {path.stat().st_size / 1e6:.0f} MB, SHA-256 {digest}")


def size_mb(folder):
    return sum(p.stat().st_size for p in Path(folder).rglob("*") if p.is_file()) / 1e6


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ffmpeg", required=True, help="the folder ffmpeg/build.sh made")
    ap.add_argument("--out", default=str(ROOT / "dist"))
    args = ap.parse_args(argv)
    if sys.platform != "win32":
        raise SystemExit("this builds on Windows only")
    out = Path(args.out).resolve()
    work, prog, downloads = out / "work", out / "work" / "program", out / "work" / "downloads"
    if work.exists():
        shutil.rmtree(work)
    prog.mkdir(parents=True)
    downloads.mkdir()
    pins = json.loads((HERE / "pins.json").read_text(encoding="utf-8"))
    version = re.search(r'__version__\s*=\s*"([^"]+)"', (ROOT / "entheoloom" / "__init__.py").read_text(encoding="utf-8")).group(1)
    commit = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, check=True).stdout.strip()
    licences = prog / "licences"

    exe = put_python(fetch(pins["python"], downloads), prog)
    ffmpeg = put_ffmpeg(Path(args.ffmpeg).resolve(), prog, licences)
    put_app(prog, dict(version=version, commit=commit, ffmpeg="../ffmpeg/bin"))
    put_hand_model(pins["hand_model"], prog, downloads, licences)
    packages = put_licences(prog, licences)
    tidy(prog, exe)
    note = dict(version=version, commit=commit, ffmpeg="../ffmpeg/bin", python=pins["python"]["version"], ffmpeg_version=ffmpeg, packages=packages)
    (prog / "app" / "installed.json").write_text(json.dumps(note, indent=1), encoding="utf-8")
    if check_dlls.main([str(prog)]):
        raise SystemExit("a DLL is missing: the program would not start on a new PC")
    say(f"program folder: {size_mb(prog):.0f} MB (python {size_mb(prog / 'python'):.0f}, ffmpeg {size_mb(prog / 'ffmpeg'):.0f}, app {size_mb(prog / 'app'):.0f})")

    tablet_zip(prog, note, out)

    inno = work / "inno"
    subprocess.run([str(fetch(pins["innosetup"], downloads)), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CURRENTUSER", "/NOICONS", f"/DIR={inno}"], check=True)
    subprocess.run([str(inno / "ISCC.exe"), "/Qp", f"/DAppVersion={version}", f"/DProgram={prog}", f"/O{out}", str(HERE / "entheoloom.iss")], check=True)
    setup = out / f"EntheoLoom-Setup-{version}.exe"
    digest = hashlib.sha256(setup.read_bytes()).hexdigest()
    (out / (setup.name + ".sha256")).write_text(f"{digest}  {setup.name}\n", encoding="ascii")
    say(f"{setup.name}: {setup.stat().st_size / 1e6:.0f} MB, SHA-256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
