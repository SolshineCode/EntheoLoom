"""Clip descriptions: a few words on what a clip shows, made ONCE from its thumbnail by the local vision model and kept
beside the clip as `<slug>.desc.json` ({model, thumbnail_sha256, description}). A new thumbnail or another model makes a
new one; otherwise the file is read and no picture is sent. Opt-in: the demo pilot's `--vision`, the co-pilot's
`describe` setting."""
import hashlib
import json
import os
from pathlib import Path

DESC_MAX = 90


def _clean(text):
    from .localmodel import one_line
    return one_line(text, DESC_MAX) if isinstance(text, str) else ""


def thumbnail(folder, slug=None):
    """The clip's thumbnail: the one its loop sidecar names, else `<slug>.jpg`; None when there is none."""
    folder = Path(folder)
    slug = slug or folder.name
    try:
        name = json.loads((folder / f"{slug}.loop.json").read_text("utf-8")).get("thumbnail")
        if isinstance(name, str) and name and "/" not in name and "\\" not in name:
            if (folder / name).is_file():
                return folder / name
    except (OSError, ValueError, AttributeError):
        pass
    p = folder / f"{slug}.jpg"
    return p if p.is_file() else None


def sidecar(folder, slug=None):
    folder = Path(folder)
    return folder / f"{slug or folder.name}.desc.json"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cached(folder, model, slug=None):
    """The stored description when it was made by `model` from the thumbnail as it is now, else None. Never asks."""
    thumb = thumbnail(folder, slug)
    if thumb is None:
        return None
    try:
        d = json.loads(sidecar(folder, slug).read_text("utf-8"))
        if d.get("model") == model and d.get("thumbnail_sha256") == _sha(thumb):
            text = _clean(d.get("description"))
            return text or None
    except (OSError, ValueError, AttributeError):
        pass
    return None


def ensure(folder, describe, model, slug=None):
    """The clip's description: the cached one, or a new one from `describe(jpeg bytes) -> text` (written beside the
    clip). None when there is no thumbnail or the model gives nothing; then nothing is written."""
    have = cached(folder, model, slug)
    if have is not None:
        return have
    thumb = thumbnail(folder, slug)
    if thumb is None or describe is None:
        return None
    jpeg = thumb.read_bytes()
    try:
        text = _clean(describe(jpeg))
    except Exception:
        text = ""
    if not text:
        return None
    dest = sidecar(folder, slug)
    tmp = dest.with_name(dest.name + f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(dict(model=model, thumbnail_sha256=hashlib.sha256(jpeg).hexdigest(), description=text),
                                  indent=1), "utf-8")
        os.replace(tmp, dest)
    except OSError:
        tmp.unlink(missing_ok=True)
    return text


def descriptions(library, names, describe, model):
    """{slug: description} for the named clips of a library (`<library>/clips/<slug>/`) that have or get one."""
    out = {}
    for n in names:
        folder = Path(library) / "clips" / n
        if folder.is_dir():
            text = ensure(folder, describe, model, n)
            if text:
                out[n] = text
    return out
