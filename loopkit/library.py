"""Loop library layout: where each clip's files live, how a slug is reserved, and a scan that lists what is there.

Layout under the library root: clips/<slug>/<slug>.mov (or .mp4), <slug>.loop.json and <slug>.jpg.
A clip folder is named by its slug (lowercase letters, digits and single hyphens, at most 48 characters, not a
Windows device name). Names inside a sidecar are bare file names relative to the clip folder, and the video's stem
must equal the slug. unique_slug reserves a slug by creating its folder, so two programs cannot take the same one.

scan() never raises for one bad clip. It returns clips, errors (clips left out, with a reason) and warnings (clips
kept, with a named thumbnail or control map file missing), all as (path relative to the library root, message).
It reports folders with bad names, case-insensitive duplicates, videos with no sidecar, and anything that resolves
outside the library root (symlinks and junctions are not followed out). It does not write videos or sidecars.
"""
import re
from pathlib import Path
from typing import List, NamedTuple, Optional, Set, Tuple

from . import sidecar

CLIPS_DIR = "clips"
MAX_SLUG = 48
_SLUG = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
_RESERVED = sidecar._RESERVED
VIDEO_EXTS = (".mov", ".mp4")


def slugify(name) -> str:
    """Lowercase letters, digits and single hyphens, at most 48 characters, never empty, never a Windows device name."""
    s = re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")[:MAX_SLUG].strip("-")
    if not s:
        return "untitled"
    return f"clip-{s}" if s in _RESERVED else s


def check_slug(slug) -> str:
    if not (isinstance(slug, str) and len(slug) <= MAX_SLUG and _SLUG.fullmatch(slug)) or slug in _RESERVED:
        raise ValueError(f"bad slug {slug!r}")
    return slug


class ClipPaths(NamedTuple):
    dir: Path
    video: Path
    sidecar: Path
    thumbnail: Path
    video_name: str
    thumbnail_name: str
    rel_video: str
    rel_sidecar: str
    rel_thumbnail: str


def clip_paths(library_root, slug: str, ext: str = ".mov") -> ClipPaths:
    """Absolute and root-relative locations for one clip."""
    check_slug(slug)
    if ext not in VIDEO_EXTS:
        raise ValueError(f"bad video extension {ext!r}")
    d = Path(library_root) / CLIPS_DIR / slug
    rel = f"{CLIPS_DIR}/{slug}"
    return ClipPaths(d, d / f"{slug}{ext}", d / f"{slug}.loop.json", d / f"{slug}.jpg", f"{slug}{ext}", f"{slug}.jpg",
                     f"{rel}/{slug}{ext}", f"{rel}/{slug}.loop.json", f"{rel}/{slug}.jpg")


def unique_slug(library_root, name) -> str:
    """slugify(name), with -2, -3 ... added until a free one is found. The clip folder is created to reserve it."""
    base = slugify(name)
    clips = Path(library_root) / CLIPS_DIR
    clips.mkdir(parents=True, exist_ok=True)
    n = 1
    while n < 100000:
        suffix = "" if n == 1 else f"-{n}"
        cand = base[:MAX_SLUG - len(suffix)].rstrip("-") + suffix
        try:
            (clips / cand).mkdir(exist_ok=False)
            return cand
        except FileExistsError:
            n += 1
    raise RuntimeError("could not find a free slug")


class Clip(NamedTuple):
    slug: str
    rel_sidecar: str
    rel_video: str
    rel_thumbnail: Optional[str]
    data: dict


class ScanResult(NamedTuple):
    clips: List[Clip]
    errors: List[Tuple[str, str]]
    warnings: List[Tuple[str, str]]


def case_duplicates(names) -> Set[str]:
    """Every name that shares its lowercase form with another name."""
    seen: dict = {}
    for n in names:
        seen.setdefault(n.lower(), []).append(n)
    return {n for group in seen.values() if len(group) > 1 for n in group}


def _inside(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root)
    except (OSError, RuntimeError):
        return False


def _scan_one(root: Path, root_real: Path, d: Path, clips, errors, warnings) -> None:
    slug = d.name
    rel_dir = f"{CLIPS_DIR}/{slug}"
    try:
        check_slug(slug)
    except ValueError:
        errors.append((rel_dir, "bad folder name (use lowercase letters, digits and single hyphens)"))
        return
    if not _inside(d, root_real):
        errors.append((rel_dir, "folder resolves outside the library"))
        return
    sc_path = d / f"{slug}.loop.json"
    rel_sc = f"{rel_dir}/{sc_path.name}"
    if not sc_path.is_file():
        for v in sorted(d.iterdir()):
            if v.suffix.lower() in VIDEO_EXTS and ".partial." not in v.name and v.is_file():
                errors.append((f"{rel_dir}/{v.name}", "video has no sidecar"))
        return
    if not _inside(sc_path, root_real):
        errors.append((rel_sc, "sidecar resolves outside the library"))
        return
    data = sidecar.load(sc_path)
    video = data["video"]
    if Path(video).stem != slug:
        raise ValueError(f"video: stem of {video!r} must equal the clip slug {slug!r}")
    if not (d / video).is_file():
        raise ValueError(f"video file missing: {rel_dir}/{video}")
    if not _inside(d / video, root_real):
        raise ValueError(f"video resolves outside the library: {rel_dir}/{video}")
    own = {video.lower(), sc_path.name.lower()}
    for name in data["control_maps"].values():
        if name.lower() in own:
            warnings.append((f"{rel_dir}/{name}", "a control map must not be the clip's own video or sidecar"))
    for name in ([data["thumbnail"]] if data["thumbnail"] else []) + list(data["control_maps"].values()):
        if name.lower() in own:
            continue
        if not (d / name).is_file():
            warnings.append((f"{rel_dir}/{name}", "named file is missing"))
        elif not _inside(d / name, root_real):
            warnings.append((f"{rel_dir}/{name}", "named file resolves outside the library"))
    th = data["thumbnail"]
    clips.append(Clip(slug, rel_sc, f"{rel_dir}/{video}", f"{rel_dir}/{th}" if th else None, data))


def control_map_paths(clip: Clip) -> dict:
    """{map name: path relative to the library root} for a scanned clip's control maps (for example
    {"depth": "clips/<slug>/<slug>.depth.mov"}). A map naming the clip's own video or sidecar is left out. Whether
    the file exists is reported by scan() as a warning; check before opening."""
    rel_dir = clip.rel_sidecar.rsplit("/", 1)[0]
    own = {clip.rel_video.rsplit("/", 1)[1].lower(), clip.rel_sidecar.rsplit("/", 1)[1].lower()}
    return {k: f"{rel_dir}/{v}" for k, v in clip.data.get("control_maps", {}).items() if v.lower() not in own}


def scan(library_root) -> ScanResult:
    """Validate every clips/<slug>/<slug>.loop.json. Never raises for a bad clip."""
    root = Path(library_root)
    clips: List[Clip] = []
    errors: List[Tuple[str, str]] = []
    warnings: List[Tuple[str, str]] = []
    base = root / CLIPS_DIR
    try:
        if not base.is_dir():
            return ScanResult(clips, errors, warnings)
        root_real = root.resolve()
        dirs = sorted(p for p in base.iterdir() if p.is_dir())
    except OSError as e:
        return ScanResult(clips, [(CLIPS_DIR, str(e))], warnings)
    dups = case_duplicates(d.name for d in dirs)
    for d in dirs:
        if d.name in dups:
            errors.append((f"{CLIPS_DIR}/{d.name}", "duplicate folder name (differs only by letter case)"))
            continue
        try:
            _scan_one(root, root_real, d, clips, errors, warnings)
        except Exception as e:  # one bad clip must never hide the rest
            errors.append((f"{CLIPS_DIR}/{d.name}/{d.name}.loop.json", str(e) or type(e).__name__))
    return ScanResult(clips, errors, warnings)
