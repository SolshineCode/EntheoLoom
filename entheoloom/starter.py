"""The starter pack: ready-made loops downloaded into the library, so a new install has something to play.

The pack is a manifest (`starter-pack.json`) plus one zip per clip, published as assets of a GitHub release. Each zip
holds exactly one library clip folder (`<slug>/...`). Every download is checked against the SHA-256 in the manifest
before anything is unpacked, a zip may only write inside its own clip folder, and a clip that is already in the
library is skipped (so a second run, or a run after a failed download, only fetches what is missing). Library clips
never carry sound: a clip whose video has a sound track is refused (its MP4/MOV boxes are read, no ffmpeg needed).
Standard library only.
"""
import hashlib
import json
import re
import shutil
import struct
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import List, NamedTuple, Optional, Sequence, Tuple

DEFAULT_URL = "https://github.com/SolshineCode/EntheoLoom/releases/download/starter-clips-v1/starter-pack.json"
FORMAT = "entheoloom-starter"
MANIFEST_MAX = 2 * 1024 * 1024              # bytes: the manifest is a small JSON list
CLIP_MAX = 1024 ** 3                        # bytes: one clip zip
TIMEOUT = 60
_SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]{0,95}$")
_WINDOWS_NAMES = {"con", "prn", "aux", "nul"} | {f"com{i}" for i in range(10)} | {f"lpt{i}" for i in range(10)}


class Result(NamedTuple):
    installed: List[str]
    skipped: List[str]
    failed: List[Tuple[str, str]]          # (slug, why)
    unknown: List[str]                     # asked for with `only` but not in the pack


def _get(url, limit):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "entheoloom-starter"}),
                                timeout=TIMEOUT) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{url} is larger than {limit} bytes")
    return data


def _check_slug(slug):
    if not isinstance(slug, str) or not _SLUG.match(slug) or slug in _WINDOWS_NAMES:
        raise ValueError(f"the starter pack lists a clip with a bad name: {slug!r}")
    return slug


def read_manifest(url):
    """The manifest as a dict, checked: format, and every clip has a safe slug, a file name, a size and a SHA-256."""
    try:
        m = json.loads(_get(url, MANIFEST_MAX).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("that address does not hold a starter pack (not JSON)") from None
    if not isinstance(m, dict) or m.get("format") != FORMAT or not isinstance(m.get("clips"), list):
        raise ValueError("that address does not hold an EntheoLoom starter pack")
    seen = set()
    for c in m["clips"]:
        if not isinstance(c, dict):
            raise ValueError("the starter pack has a bad clip entry")
        _check_slug(c.get("slug"))
        f = c.get("file")
        if not isinstance(f, str) or "/" in f or "\\" in f or not f.endswith(".zip") or f.startswith("."):
            raise ValueError(f"the starter pack lists a bad file name: {f!r}")
        if not isinstance(c.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", c["sha256"]):
            raise ValueError(f"the starter pack has no SHA-256 for {c['slug']}")
        if not isinstance(c.get("bytes"), int) or not 0 < c["bytes"] <= CLIP_MAX:
            raise ValueError(f"the starter pack has a bad size for {c['slug']}")
        if c["slug"] in seen:
            raise ValueError(f"the starter pack lists {c['slug']} twice")
        seen.add(c["slug"])
    return m


def _safe_members(z, slug):
    """Every member of the zip, refused unless it lies inside `<slug>/` (no absolute paths, drive letters or ..)."""
    names = []
    for info in z.infolist():
        n = info.filename
        p = PurePosixPath(n)
        if (n.startswith(("/", "\\")) or "\\" in n or ":" in n or not p.parts or p.parts[0] != slug
                or any(part in ("..", "") for part in p.parts)):
            raise ValueError(f"the zip for {slug} holds a file outside its folder: {n!r}")
        names.append(info)
    return names


VIDEO_EXTS = (".mov", ".mp4", ".m4v")
_CONTAINERS = {b"moov", b"trak", b"mdia"}            # the boxes on the way to a track's handler (hdlr)


def _sound_in_boxes(read, start, end, depth=0) -> bool:
    """True if a `hdlr` box with handler type `soun` lies under moov/trak/mdia in bytes start..end.
    Anything that is not a well-formed box tree stops the walk (and finds nothing)."""
    pos = start
    while pos + 8 <= end and depth < 8:
        head = read(pos, 16)
        if len(head) < 8:
            return False
        size, kind = struct.unpack(">I", head[:4])[0], head[4:8]
        hdr = 8
        if size == 1:                                     # 64-bit size follows the type
            if len(head) < 16:
                return False
            size, hdr = struct.unpack(">Q", head[8:16])[0], 16
        elif size == 0:                                   # runs to the end of its parent
            size = end - pos
        if size < hdr or pos + size > end:
            return False
        if kind == b"hdlr" and depth >= 3:
            payload = read(pos + hdr, 12)
            if len(payload) == 12 and payload[8:12] == b"soun":
                return True
        elif kind in _CONTAINERS and _sound_in_boxes(read, pos + hdr, pos + size, depth + 1):
            return True
        pos += size
    return False


def has_sound_track_bytes(data: bytes) -> bool:
    """True if this MP4/MOV (as bytes) has a sound track."""
    return _sound_in_boxes(lambda p, n: data[p:p + n], 0, len(data))


def has_sound_track(path) -> bool:
    """True if the MP4/MOV file at `path` has a sound track. Reads only box headers (seeks over the media data)."""
    with open(path, "rb") as f:
        def read(p, n):
            f.seek(p)
            return f.read(n)
        return _sound_in_boxes(read, 0, Path(path).stat().st_size)


def _install_one(base_url, c, clips_dir, tmp):
    try:
        data = _get(urllib.parse.urljoin(base_url, c["file"]), c["bytes"])
    except ValueError:                                                     # longer than the manifest says
        raise ValueError("the download does not match its checksum (wrong size)") from None
    if len(data) != c["bytes"] or hashlib.sha256(data).hexdigest() != c["sha256"]:
        raise ValueError("the download does not match its checksum")
    zpath = tmp / c["file"]
    zpath.write_bytes(data)
    out = tmp / "unpacked"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    with zipfile.ZipFile(zpath) as z:
        z.extractall(out, members=_safe_members(z, c["slug"]))
    src = out / c["slug"]
    if not src.is_dir() or not any(p.suffix == ".json" for p in src.iterdir()):
        raise ValueError("the zip holds no clip")
    loud = [p.name for p in src.rglob("*") if p.suffix.lower() in VIDEO_EXTS and p.is_file() and has_sound_track(p)]
    if loud:                                              # library clips never carry sound
        raise ValueError(f"the clip has a sound track ({', '.join(loud)}); library clips must be silent")
    dest = clips_dir / c["slug"]
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(src), str(dest))
    zpath.unlink()


def _write_note(lib, m):
    lines = ["EntheoLoom starter pack", "",
             f"Licence: {m.get('licence') or 'see the release page'}"]
    if m.get("licence_url"):
        lines.append(m["licence_url"])
    if m.get("credits"):
        lines += ["", str(m["credits"])]
    lines += ["", "Clips:"] + [f"  {c['slug']}" for c in m["clips"]]
    (lib / "STARTER-PACK.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def install(url, library, only: Optional[Sequence[str]] = None, force=False, progress=None) -> Result:
    """Download the pack's clips into `library`/clips. Skips clips already there unless `force`. `only` limits it to
    those slugs. `progress(slug, i, n)` is called before each download. A bad clip is reported, never fatal."""
    m = read_manifest(url)
    lib = Path(library)
    clips_dir = lib / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    wanted = m["clips"]
    unknown = []
    if only:
        names = {c["slug"] for c in wanted}
        unknown = [s for s in only if s not in names]
        wanted = [c for c in wanted if c["slug"] in set(only)]
    installed, skipped, failed = [], [], []
    tmp = Path(tempfile.mkdtemp(prefix=".starter-", dir=lib))
    try:
        for i, c in enumerate(wanted):
            if (clips_dir / c["slug"]).exists() and not force:
                skipped.append(c["slug"])
                continue
            if progress:
                progress(c["slug"], i + 1, len(wanted))
            try:
                _install_one(url, c, clips_dir, tmp)
                installed.append(c["slug"])
            except (OSError, ValueError, zipfile.BadZipFile) as ex:
                failed.append((c["slug"], str(ex)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    _write_note(lib, m)
    return Result(installed, skipped, failed, unknown)


def total_mb(m) -> float:
    return sum(c["bytes"] for c in m["clips"]) / 1024 ** 2
