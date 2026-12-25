"""The starter pack: ready-made loops downloaded into the library, so a new install has something to play.

The pack is a manifest (`starter-pack.json`) plus one zip per clip, published as assets of a GitHub release. Each zip
holds exactly one library clip folder (`<slug>/...`). Every download is checked against the SHA-256 in the manifest
before anything is unpacked, a zip may only write inside its own clip folder, and a clip that is already in the
library is skipped (so a second run, or a run after a failed download, only fetches what is missing). Library clips
never carry sound: a clip whose video has a sound track is refused (its MP4/MOV boxes are read, no ffmpeg needed).

Beside `clips` the manifest may hold `groups`, more clips that are only fetched when a person asks for that group:

    groups   [{id, title, words, lean: true for Lean Mode's small versions, clips: [as above], sets: [stage.loopsets]}]

A version of the program that does not know groups reads `clips` alone and goes on working as before.
Standard library only.
"""
import errno
import hashlib
import json
import re
import shutil
import struct
import tempfile
import urllib.error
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


class Cancelled(Exception):
    """The person asked the download to stop."""


class Stopped(OSError):
    """The run ended early: `reason` offline (several clips in a row could not be reached) or disk (it is full).
    `result` is what was done until then."""

    def __init__(self, text, reason, result):
        super().__init__(text)
        self.reason, self.offline, self.result = reason, reason == "offline", result


def _get(url, limit, tick=None):
    """The bytes at `url`. `tick(bytes so far)` is called for every piece; it may raise Cancelled."""
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "entheoloom-starter"}),
                                timeout=TIMEOUT) as r:
        if tick is None:
            data = r.read(limit + 1)
        else:
            parts, n = [], 0
            while n <= limit:
                tick(n)
                piece = r.read(min(256 * 1024, limit + 1 - n))
                if not piece:
                    break
                parts.append(piece)
                n += len(piece)
            tick(n)
            data = b"".join(parts)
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
    groups = m.get("groups", [])
    if not isinstance(groups, list) or len(groups) > 16:
        raise ValueError("the starter pack has a bad list of groups")
    ids = set()
    for g in groups:
        if not isinstance(g, dict) or not isinstance(g.get("clips"), list) or not isinstance(g.get("title"), str) or not isinstance(g.get("sets", []), list):
            raise ValueError("the starter pack has a bad group")
        if _check_slug(g.get("id")) in ids:
            raise ValueError(f"the starter pack lists the group {g['id']} twice")
        ids.add(g["id"])
    seen = set()
    for c in m["clips"] + [c for g in groups for c in g["clips"]]:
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


def _install_one(base_url, c, clips_dir, tmp, tick=None):
    try:
        data = _get(urllib.parse.urljoin(base_url, c["file"]), c["bytes"], **(dict(tick=tick) if tick else {}))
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


def chosen(m, groups=(), base=True):
    """The clips of the pack itself (`base`) and of the groups asked for. ValueError for a group it does not have."""
    known = {g["id"]: g for g in m.get("groups", [])}
    for g in groups:
        if g not in known:
            raise ValueError(f"the starter pack has no group {str(g)[:40]!r}")
    return (list(m["clips"]) if base else []) + [c for k, g in known.items() if k in groups for c in g["clips"]]


def missing(m, library, groups=(), base=True):
    """The pack's clips that are not in the library yet."""
    return [c for c in chosen(m, groups, base) if not (Path(library) / "clips" / c["slug"]).exists()]


def _put_sets(m, lib, groups):
    """The sets (stage.loopsets) that belong to the groups: small texts, written only where there is none yet."""
    for g in m.get("groups", []):
        for d in g.get("sets", []) if g["id"] in groups else ():
            if not isinstance(d, dict) or not isinstance(d.get("id"), str) or not _SLUG.match(d["id"]) or d["id"] in _WINDOWS_NAMES:
                continue
            (lib / "sets").mkdir(exist_ok=True)
            try:
                with open(lib / "sets" / f"{d['id']}.json", "x", encoding="utf-8") as f:
                    json.dump(d, f, indent=1)
            except FileExistsError:
                pass


def room_needed(clips) -> int:
    """Bytes of disk space to fetch these clips: unpacked they are about a tenth larger, one zip lies beside its
    unpacked clip for a moment, and a little is left over for the computer itself."""
    if not clips:
        return 0
    return int(sum(c["bytes"] for c in clips) * 1.15 + 2 * max(c["bytes"] for c in clips) + 200 * 1024 ** 2)


def install(url, library, only: Optional[Sequence[str]] = None, force=False, progress=None, tick=None, installed_one=None,
            give_up_after=0, groups: Sequence[str] = (), base=True) -> Result:
    """Download the pack's clips into `library`/clips. Skips clips already there unless `force`. `only` limits it to
    those slugs. `groups`: also these groups of the pack; `base=False`: only them. `progress(slug, i, n)` is called before each download. A bad clip is reported, never fatal.
    For the panel: `tick(bytes of this clip so far)` may raise Cancelled, which ends the run with nothing half done;
    `installed_one(slug)` follows each clip; after `give_up_after` clips in a row that could not be reached the run ends
    with Stopped, and so does a full disk (0: it tries them all)."""
    m = read_manifest(url)
    lib = Path(library)
    clips_dir = lib / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    wanted = chosen(m, groups, base)
    if only:                                               # a name is enough, whichever group it is in
        wanted = chosen(m, [g["id"] for g in m.get("groups", [])])
    unknown = []
    if only:
        names = {c["slug"] for c in wanted}
        unknown = [s for s in only if s not in names]
        wanted = [c for c in wanted if c["slug"] in set(only)]
    installed, skipped, failed = [], [], []
    tmp = Path(tempfile.mkdtemp(prefix=".starter-", dir=lib))
    lost = 0
    try:
        for i, c in enumerate(wanted):
            if (clips_dir / c["slug"]).exists() and not force:
                skipped.append(c["slug"])
                continue
            if progress:
                progress(c["slug"], i + 1, len(wanted))
            try:
                _install_one(url, c, clips_dir, tmp, tick)
                installed.append(c["slug"])
                lost = 0
                if installed_one:
                    installed_one(c["slug"])
            except (OSError, ValueError, zipfile.BadZipFile) as ex:
                failed.append((c["slug"], str(ex)))
                no_answer = isinstance(ex, (urllib.error.URLError, TimeoutError, ConnectionError))
                lost = lost + 1 if no_answer and not isinstance(ex, urllib.error.HTTPError) else 0
                full = isinstance(ex, OSError) and ex.errno == errno.ENOSPC
                if give_up_after and (full or lost >= give_up_after):
                    raise Stopped(str(ex), "disk" if full else "offline", Result(installed, skipped, failed, unknown)) from None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not only:
        _put_sets(m, lib, set(groups))
    _write_note(lib, m)
    return Result(installed, skipped, failed, unknown)


def total_mb(m) -> float:
    return sum(c["bytes"] for c in m["clips"]) / 1024 ** 2
