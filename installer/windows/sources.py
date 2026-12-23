"""Collects the source code that must be offered beside a released setup file: `python sources.py [--out FOLDER]`.

The setup file contains FFmpeg twice (the gyan.dev program and the libraries inside PyAV), both under the GPL. Whoever
publishes the setup file has to keep the matching source available. This downloads what sources.json names, checks
every file against its SHA-256 and packs it as EntheoLoom-Setup-sources.zip, to be put next to the setup file in the
release. It publishes nothing. What it does not hold is said in the README it writes. Standard library only.
"""
import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
README = """Source code for the FFmpeg builds inside the EntheoLoom Windows setup file
=======================================================================

ffmpeg-gyan/   the program ffmpeg.exe and its libraries: FFmpeg, x264 and x265 at the versions of the gyan.dev build
               (8.1.2-full_build-shared). Its other libraries and their exact versions are listed in the README of
               that build, installed as licences/ffmpeg/README.txt. They are NOT in this archive; their projects
               publish them, and https://www.gyan.dev/ffmpeg/builds/ describes the build.
ffmpeg-pyav/   the libraries inside the Python package av 18.1.1: FFmpeg and everything it is built with, and the
               build scripts and patches of https://github.com/PyAV-Org/pyav-ffmpeg (release 8.1.3-1)

EntheoLoom itself is installed as readable source; its repository is https://github.com/SolshineCode/EntheoLoom.
The other parts of the setup file, their licences and addresses are in THIRD_PARTY_NOTICES.md.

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
    out = Path(ap.parse_args(argv).out)
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    target = out / "EntheoLoom-Setup-sources.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as z:            # the files are compressed already
        for row in rows:
            print(f"[sources] {row['folder']}/{row['file']}", flush=True)
            z.writestr(f"{row['folder']}/{row['file']}", fetch(row))
        z.writestr("README.txt", README + "".join(f"{r['sha256']}  {r['folder']}/{r['file']}\n  from {r['url']}\n" for r in rows))
    print(f"[sources] {target}: {len(rows)} files, {target.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
