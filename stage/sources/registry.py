"""Live source ids: `live:spout:<sender name>` and `live:camera:<index or name>`.

A live source is addressed by a clip id so it can sit in a grid cell like a clip. This module only parses and
validates ids and builds the small dict the model's `slot_set` takes; it opens nothing.

Limits that come from elsewhere: the model keeps a clip id of at most 64 characters (`stage.model.clean_clip`), so
the whole id, prefix included, must fit in 64. A Spout sender name longer than 53 characters therefore cannot be
addressed (`list_sources` marks such a sender `ok: False` with the reason). Names must be canonical: no leading or
trailing space, no control, format, separator, surrogate or unassigned characters, so one source has one id.
"""
import re
import unicodedata
from collections import namedtuple

PREFIX = "live:"
KINDS = ("spout", "camera")
MAX_ID = 64
MAX_CAMERA_INDEX = 63

_NUMBERISH = re.compile(r"[+-]?[\d.,]+")

SourceId = namedtuple("SourceId", "kind name id")


class SourceIdError(ValueError):
    pass


def is_live_id(clip_id):
    """True for any string that starts with `live:` (valid or not): such ids are never clip paths."""
    return isinstance(clip_id, str) and clip_id.startswith(PREFIX)


def _clean_name(name, what):
    if not name:
        raise SourceIdError(f"{what}: the name is empty")
    if name != name.strip():
        raise SourceIdError(f"{what}: the name has leading or trailing space")
    for ch in name:
        cat = unicodedata.category(ch)
        if cat[0] == "C" or cat in ("Zl", "Zp") or ch in "  ":
            raise SourceIdError(f"{what}: the name has a control or invisible character (U+{ord(ch):04X})")
    return name


def parse(clip_id):
    """`SourceId(kind, name, id)` for a valid live id, else SourceIdError (a ValueError)."""
    if not isinstance(clip_id, str):
        raise SourceIdError("a live source id is a string")
    if not clip_id.startswith(PREFIX):
        raise SourceIdError("a live source id starts with 'live:'")
    if len(clip_id) > MAX_ID:
        raise SourceIdError(f"a live source id is at most {MAX_ID} characters (the model's clip id limit)")
    kind, sep, name = clip_id[len(PREFIX):].partition(":")
    if not sep or kind not in KINDS:
        raise SourceIdError("a live source id is live:spout:<sender> or live:camera:<index or name>")
    _clean_name(name, kind)
    if kind == "camera" and _NUMBERISH.fullmatch(name):          # a number is an index, and only the canonical form
        if not (name.isascii() and name.isdigit()) or name != str(int(name)) or int(name) > MAX_CAMERA_INDEX:
            raise SourceIdError(f"a camera index is a plain number from 0 to {MAX_CAMERA_INDEX}")
    return SourceId(kind, name, clip_id)


def validate(clip_id):
    """True when `clip_id` is a valid live source id."""
    try:
        parse(clip_id)
        return True
    except SourceIdError:
        return False


def make_id(kind, name):
    """The id for a sender name or camera index / name. Raises SourceIdError if it would not be valid."""
    return parse(f"{PREFIX}{kind}:{name}").id


def camera_index(sid):
    """The camera index for an id whose name is a number, else None (the name is then a device name)."""
    return int(sid.name) if sid.kind == "camera" and sid.name.isascii() and sid.name.isdigit() else None


def clip_dict(clip_id):
    """What the model's `slot_set` takes (`clip`): a live source sits in a slot like an image clip."""
    sid = parse(clip_id)
    label = sid.name if sid.kind == "spout" else (f"camera {sid.name}" if camera_index(sid) is not None else sid.name)
    return dict(id=sid.id, name=f"Live: {label}", beats=4, frames=1, fps=30)
