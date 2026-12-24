"""Brings the museum models of models.json into a folder and checks every file.

    python tools/museum/fetch.py FOLDER [NAME ...]

Only from the Smithsonian's own file server, only what its Open Access API marked CC0, and only when the SHA-256 is the one we looked at. A file that is there and right is not fetched again."""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HOST = "https://3d-api.si.edu/"
LIST = Path(__file__).with_name("models.json")


def right(path, row):
    return path.is_file() and path.stat().st_size == row["bytes"] and hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]


def fetch(row, folder, opener=urllib.request.urlopen):
    """-> "there" or "fetched". ValueError when the licence, the place or the file is not what the list says; then nothing is left behind."""
    if row["licence"] != "CC0" or not row["file"].startswith(HOST):
        raise ValueError(f"{row['name']}: only CC0 files from {HOST} are fetched")
    out = Path(folder) / (row["name"] + ".glb")
    if right(out, row):
        return "there"
    ask = urllib.request.Request(row["file"], headers={"User-Agent": "entheoloom museum models"})
    with opener(ask, timeout=120) as r:
        data = r.read(row["bytes"] + 1)
    if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"{row['name']}: the museum's file is not the one we know; it was not saved")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    out.with_suffix(".json").write_text(json.dumps({k: row[k] for k in ("title", "maker", "date", "unit", "id", "record", "licence")}, indent=1, ensure_ascii=False), encoding="utf-8")
    return "fetched"


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if not a:
        sys.exit(__doc__)
    bad = 0
    for row in json.loads(LIST.read_text(encoding="utf-8")):
        if not a[1:] or row["name"] in a[1:]:
            try:
                print(row["name"], fetch(row, a[0]))
            except (OSError, ValueError) as ex:
                bad += 1
                print(row["name"], "not fetched:", ex)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
