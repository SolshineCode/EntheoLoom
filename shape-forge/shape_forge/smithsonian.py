"""Museum scans from the Smithsonian's Open Access collection (CC0) as models for EntheoLoom and Sculta.

    python -m shape_forge.smithsonian search life mask            # CC0 3D scans, with the file each would use
    python -m shape_forge.smithsonian fetch 3d_package:<id> --name lincoln [--install LIBRARY]
    python -m shape_forge.smithsonian install lincoln LIBRARY

Searching uses the Open Access API (https://api.si.edu). Set SI_API_KEY to a free api.data.gov key
(https://api.data.gov/signup/); without one the shared DEMO_KEY allows only a few searches an hour. Results are
cached in scans/search.json, so `fetch` needs no key: the files themselves come from 3d-api.si.edu.

Only packages marked CC0 are listed. Fetched models land in scans/<name>.glb beside scans/<name>.json, the record
they came from (title, museum unit, record link, licence, file). A Sculta scene can start from one with
load("scans/<name>.glb") | remesh(voxel_size=...).
"""
import argparse
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCANS = ROOT / "scans"
CACHE = SCANS / "search.json"
API = "https://api.si.edu/openaccess/api/v1.0/search"
FILES_HOST = "https://3d-api.si.edu/"
MAX_BYTES = 150_000_000
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,57}")       # EntheoLoom's model-name rule
_AGENT = "shape-forge (museum scan fetcher)"


class SmithsonianError(RuntimeError):
    pass


@dataclass
class ScanFile:
    url: str
    filename: str
    category: str
    file_type: str
    size: int

    @property
    def kind(self):
        """"glb", "ply", or "" for anything this tool does not use (Draco glb, usdz, zip, obj...)."""
        t = self.file_type.lower()
        if t == "glb" and "draco" not in self.filename.lower():
            return "glb"
        if t == "ply":
            return "ply"
        return ""


@dataclass
class Scan:
    package: str
    title: str
    unit: str
    record_link: str
    thumbnail: str = ""
    files: list = field(default_factory=list)


# ---------------------------------------------------------------- search

def _attrs(res):
    out = {}
    for a in res.get("attributes") or []:
        if isinstance(a, dict):
            out.update(a)
    return out


def parse_search(payload):
    """Open Access search JSON -> one Scan per CC0 3D package (a record can hold several: one per bone, say)."""
    rows = ((payload or {}).get("response") or {}).get("rows") or []
    scans = []
    for row in rows:
        dn = (row.get("content") or {}).get("descriptiveNonRepeating") or {}
        for m in (dn.get("online_media") or {}).get("media") or []:
            if m.get("type") != "3d_voyager" or (m.get("usage") or {}).get("access") != "CC0":
                continue
            files = []
            for res in m.get("resources") or []:
                a = _attrs(res)
                url = res.get("url") or ""
                if not url.startswith(FILES_HOST):
                    continue
                files.append(ScanFile(url=url, filename=res.get("filename") or url.rsplit("/", 1)[-1],
                                      category=res.get("category") or "", file_type=str(a.get("FILE_TYPE", "")),
                                      size=int(a.get("FILE_SIZE") or 0)))
            scans.append(Scan(package=m.get("voyagerId") or m.get("id", ""), title=row.get("title", ""),
                              unit=row.get("unitCode", ""), record_link=dn.get("record_link", ""),
                              thumbnail=m.get("thumbnail", ""), files=files))
    return scans


_CATEGORY_ORDER = {"low resolution": 0, "medium resolution": 1, "full resolution": 2}


def pick_file(scan, max_bytes=MAX_BYTES):
    """The file to use: a plain (not Draco) .glb, low resolution first, else a raw .ply scan; None if neither fits."""
    usable = [f for f in scan.files if f.kind and (f.size or 0) <= max_bytes]
    if not usable:
        return None
    return min(usable, key=lambda f: (f.kind != "glb", _CATEGORY_ORDER.get(f.category.lower(), 3), f.size))


def _key():
    return os.environ.get("SI_API_KEY") or "DEMO_KEY"


def _http_get(url):
    req = urllib.request.Request(url, headers={"User-Agent": _AGENT})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        return e.read()


def search(terms, rows=20, get=None, cache=CACHE):
    """CC0 3D scans matching `terms`. Adds them to `cache` (a JSON file) for `fetch` later."""
    get = get or _http_get
    words = " ".join(terms) if isinstance(terms, (list, tuple)) else str(terms)
    q = "3d_package" + (f" AND {words}" if words.strip() else "")
    url = API + "?" + urllib.parse.urlencode(dict(q=q, rows=int(rows), api_key=_key()))
    try:
        payload = json.loads(get(url))
    except ValueError as e:
        raise SmithsonianError(f"the Open Access API did not answer with JSON: {e}")
    err = payload.get("error") if isinstance(payload, dict) else None
    if err:
        raise SmithsonianError(f"Open Access API: {err.get('message', err)} - get a free key at "
                               "https://api.data.gov/signup/ and set SI_API_KEY")
    scans = parse_search(payload)
    if cache is not None:
        _remember(scans, Path(cache))
    return scans


def _remember(scans, cache):
    known = {}
    if cache.exists():
        try:
            known = json.loads(cache.read_text(encoding="utf-8"))
        except ValueError:
            known = {}
    for s in scans:
        known[s.package] = asdict(s)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(known, indent=1), encoding="utf-8")


def cached_scan(package, cache=CACHE):
    try:
        d = json.loads(Path(cache).read_text(encoding="utf-8"))[package]
    except (OSError, ValueError, KeyError):
        raise SmithsonianError(f"{package} is not in the saved results: search for it first")
    d["files"] = [ScanFile(**f) for f in d.get("files", [])]
    return Scan(**d)


# ---------------------------------------------------------------- PLY -> GLB

_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
              "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
              "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def _read_ply(path):
    data = Path(path).read_bytes()
    end = data.find(b"end_header")
    if not data.startswith(b"ply") or end < 0:
        raise SmithsonianError(f"{Path(path).name} is not a PLY file")
    body_at = data.index(b"\n", end) + 1
    fmt, elements = None, []
    for line in data[:end].decode("ascii", "replace").splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "format":
            fmt = p[1]
        elif p[0] == "element":
            elements.append(dict(name=p[1], count=int(p[2]), props=[]))
        elif p[0] == "property" and elements:
            if p[1] == "list":
                elements[-1]["props"].append(("list", p[4], _PLY_TYPES[p[2]], _PLY_TYPES[p[3]]))
            else:
                elements[-1]["props"].append(("scalar", p[2], _PLY_TYPES[p[1]]))
    if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise SmithsonianError(f"unsupported PLY format {fmt!r}")
    verts, faces = None, []
    if fmt == "ascii":
        tokens = data[body_at:].split()
        i = 0
        for el in elements:
            rows = []
            for _ in range(el["count"]):
                row = {}
                for prop in el["props"]:
                    if prop[0] == "list":
                        n = int(tokens[i]); i += 1
                        row[prop[1]] = [int(t) for t in tokens[i:i + n]]; i += n
                    else:
                        row[prop[1]] = float(tokens[i]); i += 1
                rows.append(row)
            if el["name"] == "vertex":
                verts = np.array([[r["x"], r["y"], r["z"]] for r in rows], dtype=np.float64).reshape(-1, 3)
            elif el["name"] == "face":
                key = el["props"][0][1] if el["props"] else None
                faces = [r[key] for r in rows] if key else []
    else:
        e = "<" if fmt == "binary_little_endian" else ">"
        off = body_at
        for el in elements:
            if all(p[0] == "scalar" for p in el["props"]):
                dt = np.dtype([(p[1], e + p[2]) for p in el["props"]])
                arr = np.frombuffer(data, dtype=dt, count=el["count"], offset=off)
                off += dt.itemsize * el["count"]
                if el["name"] == "vertex":
                    verts = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)
                continue
            # a list element (faces): try the fast path where every face is a triangle, else walk it
            out = []
            if len(el["props"]) == 1 and el["props"][0][0] == "list":
                _, _, ct, it = el["props"][0]
                cdt, idt = np.dtype(e + ct), np.dtype(e + it)
                rec = np.dtype([("n", cdt), ("i", idt, (3,))])
                n = el["count"]
                if off + rec.itemsize * n <= len(data):
                    tri = np.frombuffer(data, dtype=rec, count=n, offset=off)
                    if (tri["n"] == 3).all():
                        out = tri["i"].astype(np.int64).tolist()
                        off += rec.itemsize * n
                if not out and n:
                    for _ in range(n):
                        k = int(np.frombuffer(data, dtype=cdt, count=1, offset=off)[0]); off += cdt.itemsize
                        out.append(np.frombuffer(data, dtype=idt, count=k, offset=off).tolist()); off += idt.itemsize * k
            else:
                for _ in range(el["count"]):
                    row = {}
                    for prop in el["props"]:
                        if prop[0] == "list":
                            cdt, idt = np.dtype(e + prop[2]), np.dtype(e + prop[3])
                            k = int(np.frombuffer(data, dtype=cdt, count=1, offset=off)[0]); off += cdt.itemsize
                            row[prop[1]] = np.frombuffer(data, dtype=idt, count=k, offset=off).tolist()
                            off += idt.itemsize * k
                        else:
                            dt = np.dtype(e + prop[2]); off += dt.itemsize
                    out.append(next(iter(row.values()), []))
            if el["name"] == "face":
                faces = out
    if verts is None:
        raise SmithsonianError(f"{Path(path).name} has no vertices")
    return verts, faces


def _write_glb(path, positions, triangles):
    pos = np.ascontiguousarray(positions, dtype=np.float32)
    idx = np.ascontiguousarray(triangles, dtype=np.uint32).reshape(-1)
    pb, ib = pos.tobytes(), idx.tobytes()
    doc = {"asset": {"version": "2.0", "generator": "shape-forge"}, "scene": 0, "scenes": [{"nodes": [0]}],
           "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
           "accessors": [
               {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
                "min": pos.min(axis=0).tolist(), "max": pos.max(axis=0).tolist()},
               {"bufferView": 1, "componentType": 5125, "count": len(idx), "type": "SCALAR"}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pb), "target": 34962},
                           {"buffer": 0, "byteOffset": len(pb), "byteLength": len(ib), "target": 34963}],
           "buffers": [{"byteLength": len(pb) + len(ib)}]}
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    binary = pb + ib
    binary += b"\0" * (-len(binary) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(binary), 0x004E4942) + binary
    Path(path).write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)


def ply_to_glb(src, out):
    """A PLY scan (ascii or binary) as a .glb: positions and triangles (polygons split as fans). Colours are dropped."""
    verts, faces = _read_ply(src)
    tris = [(f[0], f[i], f[i + 1]) for f in faces if len(f) >= 3 for i in range(1, len(f) - 1)]
    if not tris:
        raise SmithsonianError(f"{Path(src).name} is a point cloud (no faces), not a surface")
    if min(min(t) for t in tris) < 0 or max(max(t) for t in tris) >= len(verts):
        raise SmithsonianError(f"{Path(src).name} has a face that names a vertex it does not have")
    _write_glb(out, verts, np.array(tris, dtype=np.int64))
    return Path(out)


# ---------------------------------------------------------------- fetch / install

def _download(url, dest):
    if not url.startswith(FILES_HOST):
        raise SmithsonianError(f"not a Smithsonian 3D file: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": _AGENT})
    with urllib.request.urlopen(req, timeout=300) as r:
        if not r.geturl().startswith(FILES_HOST):               # urllib follows redirects anywhere, even to http
            raise SmithsonianError(f"{url} redirected off the Smithsonian's file host: refused")
        _save(r, url, dest)


def _save(r, url, dest):
    with open(dest, "wb") as f:
        got = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            got += len(chunk)
            if got > MAX_BYTES:
                raise SmithsonianError(f"{url} is larger than {MAX_BYTES // 1_000_000} MB")
            f.write(chunk)


def _glb_refusal(path):
    with open(path, "rb") as f:
        head = f.read(20)
        if len(head) < 20 or head[:4] != b"glTF":
            return "the download is not a .glb file"
        n = struct.unpack_from("<I", head, 12)[0]
        try:
            doc = json.loads(f.read(min(n, MAX_BYTES)))          # the whole JSON chunk, however long
        except ValueError:
            return "the download is a broken .glb file"
    used = set(doc.get("extensionsRequired", [])) | set(doc.get("extensionsUsed", []))
    if {"KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_meshopt_compression"} & used:
        return "it is a compressed (Draco/meshopt) .glb, which EntheoLoom does not read"
    return ""


def fetch(scan, name, scans=SCANS, download=None):
    """Download the scan's best file into `scans`/<name>.glb (converting a PLY) and write <name>.json beside it."""
    if not _NAME.fullmatch(name or ""):
        raise SmithsonianError(f"a model name is lower case letters, digits, - and _: {name!r}")
    f = pick_file(scan)
    if f is None:
        raise SmithsonianError(f"{scan.package} ({scan.title}) has no .glb or .ply file this tool can use")
    scans = Path(scans)
    scans.mkdir(parents=True, exist_ok=True)
    out = scans / f"{name}.glb"
    download = download or _download
    with tempfile.TemporaryDirectory(dir=scans) as tmp:
        raw = Path(tmp) / ("raw" + Path(f.filename).suffix.lower())
        download(f.url, raw)
        if f.kind == "ply":
            ply_to_glb(raw, Path(tmp) / "conv.glb")
            raw = Path(tmp) / "conv.glb"
        why = _glb_refusal(raw)
        if why:
            raise SmithsonianError(f"{f.filename}: {why}")
        shutil.move(str(raw), out)
    record = dict(title=scan.title, unit=scan.unit, record_link=scan.record_link, package=scan.package,
                  license="CC0", file=f.filename, url=f.url, category=f.category,
                  source="Smithsonian Open Access")
    (scans / f"{name}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return out


def install(name, library, scans=SCANS):
    """Copy scans/<name>.glb (and its source record) into LIBRARY/models for EntheoLoom."""
    if not _NAME.fullmatch(name or ""):
        raise SmithsonianError(f"a model name is lower case letters, digits, - and _: {name!r}")
    src = Path(scans) / f"{name}.glb"
    if not src.exists():
        raise SmithsonianError(f"no {src}: fetch it first")
    dest = Path(library) / "models"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest / src.name)
    rec = Path(scans) / f"{name}.json"
    if rec.exists():
        shutil.copy2(rec, dest / rec.name)
    return dest / src.name


# ---------------------------------------------------------------- CLI

def _mb(n):
    return f"{n / 1e6:.1f} MB" if n else "? MB"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="list CC0 3D scans")
    s.add_argument("terms", nargs="*")
    s.add_argument("--rows", type=int, default=20)
    f = sub.add_parser("fetch", help="download one scan (by package id from a search) into scans/")
    f.add_argument("package")
    f.add_argument("--name", required=True)
    f.add_argument("--install", metavar="LIBRARY")
    i = sub.add_parser("install", help="copy a fetched scan into LIBRARY/models")
    i.add_argument("name")
    i.add_argument("library")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "search":
            scans = search(a.terms, rows=a.rows, get=_http_get, cache=CACHE)
            shown = 0
            for sc in scans:
                pf = pick_file(sc)
                if pf is None:
                    continue
                shown += 1
                print(f"{sc.package}  {sc.title}  [{sc.unit}]\n    {pf.filename} ({pf.kind}, {_mb(pf.size)})"
                      f"  {sc.record_link}")
            print(f"{shown} usable CC0 scan(s)" + ("" if os.environ.get("SI_API_KEY") else
                  "  (DEMO_KEY: set SI_API_KEY for more searches an hour)"))
        elif a.cmd == "fetch":
            out = fetch(cached_scan(a.package, cache=CACHE), a.name)
            print(f"fetched {out}")
            if a.install:
                print(f"installed {install(a.name, a.install)}")
        elif a.cmd == "install":
            print(f"installed {install(a.name, a.library)}")
    except (SmithsonianError, OSError, urllib.error.URLError) as ex:
        print(ex, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
