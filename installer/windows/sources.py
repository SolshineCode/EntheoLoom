"""Fetches the source code of the bundled ffmpeg, for building it and for publishing it beside a setup file:

    python sources.py --out dist [--keep FOLDER]

The setup file contains FFmpeg and x264, which are under the GPL: whoever publishes it has to offer exactly the source it
was built from. This downloads what sources.json names, checks every file against its SHA-256, leaves the files in
FOLDER for ffmpeg/build.sh, and packs the same files with the build script as EntheoLoom-Setup-sources.zip. The source of
the Python packages under the GPL (sources_packages.json: Ableton Link) goes into the same zip. It publishes nothing. Standard library only.
"""
import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
README = """Source code of the GPL parts inside the EntheoLoom Windows setup file: ffmpeg and Ableton Link
============================================================================================

archives/      every source archive that ffmpeg.exe, ffprobe.exe and their DLLs were built from, unchanged
build.sh       how they were built: Ubuntu 24.04, packages gcc-mingw-w64-x86-64-posix g++-mingw-w64-x86-64-posix nasm meson
               ninja-build cmake pkg-config, then:  ./build.sh archives out
packages/      the source of the Python package LinkPython-extern, which contains Ableton Link. It is installed as its authors
               built it (the wheel on pypi.org); to build it: pip install packages/linkpython_extern-1.3.0.tar.gz

The compiler, its runtime and Ubuntu's mingw-w64 are not included; the installed licences/ffmpeg/README.txt names their
versions. EntheoLoom itself is installed as readable source: https://github.com/SolshineCode/EntheoLoom.

SHA-256 and where each archive came from:
"""


def fetch(row):
    if not row["url"].startswith("https://"):
        raise SystemExit(f"not https: {row['url']}")
    with urllib.request.urlopen(urllib.request.Request(row["url"], headers={"User-Agent": "entheoloom-build"}), timeout=180) as r:
        data = r.read()
    got = hashlib.sha256(data).hexdigest()
    if got != row["sha256"]:
        raise SystemExit(f"{row['file']}: the SHA-256 is {got}, not the pinned {row['sha256']}")
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="dist")
    ap.add_argument("--keep", help="also leave the archives in this folder")
    a = ap.parse_args(argv)
    out, keep = Path(a.out), Path(a.keep) if a.keep else None
    for folder in filter(None, (out, keep)):
        folder.mkdir(parents=True, exist_ok=True)
    rows = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    target = out / "EntheoLoom-Setup-sources.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as z:            # the archives are compressed already
        for row in rows:
            print(f"[sources] {row['file']}", flush=True)
            data = fetch(row)
            z.writestr(f"archives/{row['file']}", data)
            if keep:
                (keep / row["file"]).write_bytes(data)
        packages = json.loads((HERE / "sources_packages.json").read_text(encoding="utf-8"))
        for row in packages:
            print(f"[sources] {row['file']}", flush=True)
            z.writestr(f"packages/{row['file']}", fetch(row))
        rows += packages
        z.write(HERE / "ffmpeg" / "build.sh", "build.sh")
        z.writestr("README.txt", README + "".join(f"{r['sha256']}  {r['file']}\n  {r['url']}\n" for r in rows))
    print(f"[sources] {target}: {len(rows)} archives, {target.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
