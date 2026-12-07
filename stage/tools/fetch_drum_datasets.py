"""Fetch the drum ground-truth datasets into datasets/ with plain HTTPS (no tokens, no logins).

  python -m stage.tools.fetch_drum_datasets [--root datasets] [--only mdb|idmt]

MDB Drums (CC BY-NC-SA 4.0): https://github.com/CarlSouthall/MDBDrums
  full mixes, drum-only stems, class annotations and beat annotations of 23 MedleyDB tracks (the multitrack
  folder, about 1.8 GB, is skipped). About 350 MB.
IDMT-SMT-Drums V2 (CC BY-NC-ND 4.0): https://zenodo.org/records/7544164
  104 drum loops (real kits, sample libraries, drum machines) with kick / snare / hi-hat onsets. 287 MB zip.

Audio is never committed: datasets/ is listed in .gitignore. See datasets/README.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
import zipfile

MDB_TREE = "https://api.github.com/repos/CarlSouthall/MDBDrums/git/trees/master?recursive=1"
MDB_RAW = "https://raw.githubusercontent.com/CarlSouthall/MDBDrums/master/"
MDB_KEEP = ("MDB Drums/audio/full_mix/", "MDB Drums/audio/drum_only/", "MDB Drums/annotations/class/",
            "MDB Drums/annotations/beats/", "MDB Drums/annotations/subclass/")
IDMT_ZIP = "https://zenodo.org/api/records/7544164/files/IDMT-SMT-DRUMS-V2.zip/content"
UA = {"User-Agent": "dataset-fetch/1.0"}


def _get(url, dest=None):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        if dest is None:
            return r.read()
        tmp = dest + ".part"
        with open(tmp, "wb") as fh:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                fh.write(b)
        os.replace(tmp, dest)
    return None


def fetch_mdb(root, say=print):
    out = os.path.join(root, "mdb_drums")
    tree = json.loads(_get(MDB_TREE))["tree"]
    files = [(e["path"], int(e.get("size", 0))) for e in tree
             if e["type"] == "blob" and e["path"].startswith(MDB_KEEP)]
    for i, (p, size) in enumerate(files):
        rel = p[len("MDB Drums/"):]
        dest = os.path.join(out, *rel.split("/"))
        if os.path.exists(dest) and os.path.getsize(dest) == size:
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        _get(MDB_RAW + urllib.parse.quote(p), dest)
        say(f"[mdb {i + 1}/{len(files)}] {rel}")
    say(f"MDB Drums: {len(files)} files in {out}")


def fetch_idmt(root, say=print):
    out = os.path.join(root, "idmt_smt_drums")
    os.makedirs(out, exist_ok=True)
    z = os.path.join(out, "IDMT-SMT-DRUMS-V2.zip")
    if not os.path.exists(z) or os.path.getsize(z) != 287075649:
        say("IDMT-SMT-Drums: downloading 287 MB from Zenodo")
        _get(IDMT_ZIP, z)
    base = os.path.realpath(out)
    with zipfile.ZipFile(z) as zf:
        for m in zf.infolist():
            target = os.path.realpath(os.path.join(out, m.filename))
            if not target.startswith(base + os.sep):          # no path traversal out of the folder
                continue
            if m.is_dir() or not m.filename.lower().endswith((".wav", ".xml", ".svl", ".txt", ".pdf")):
                continue
            if os.path.exists(target) and os.path.getsize(target) == m.file_size:
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(m) as src, open(target, "wb") as dst:
                dst.write(src.read())
    say(f"IDMT-SMT-Drums: extracted into {out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m stage.tools.fetch_drum_datasets")
    p.add_argument("--root", default="datasets")
    p.add_argument("--only", choices=("mdb", "idmt"), default=None)
    a = p.parse_args(argv)
    if a.only in (None, "mdb"):
        fetch_mdb(a.root)
    if a.only in (None, "idmt"):
        fetch_idmt(a.root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
