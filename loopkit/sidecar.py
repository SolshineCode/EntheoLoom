"""The loop sidecar: a small versioned JSON file (<slug>.loop.json) that sits next to each loop video.

Contract (see FORMAT.md for every field). format is "psyloop", version is 1, and readers reject only a HIGHER
version. Authoritative fields are the video's frames, beats, fps (a rational {"num", "den"}), size and codec.
bpm and duration_s are derived and are recomputed on every load, never trusted. All file names inside a sidecar
(video, thumbnail, control_maps values) are bare names relative to the sidecar's own folder: no slashes, only
[A-Za-z0-9._-], no Windows reserved stem, and the video's extension must match its codec. Unknown top-level keys
are preserved through validate, load and save so a newer writer's data survives an older tool.

validate() cleans field by field: a bad required field raises ValueError naming the field, a bad optional field is
dropped or defaulted. It is idempotent: validate(validate(x)) == validate(x). A sidecar file over 256 KB is
refused before it is parsed. This module never touches the video except fingerprint(), and knows nothing about
the library folder layout (see library.py).
"""
import hashlib
import json
import math
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Tuple

from . import beats as _beats
from .encode import CODECS, codec_ext

FORMAT = "psyloop"
VERSION = 1
MAX_BYTES = 256 * 1024
MIN_DIM, MAX_DIM, MAX_FRAMES, MAX_BEATS = 4, 16384, 1_000_000, 1_000_000
CLOSURES = ("exact", "crossfade", "pingpong", "none")
ALPHAS = ("none", "luma", "channel")
RANGES = ("full", "limited")
MAX_NAME, MAX_TAGS, MAX_TAG_LEN, MAX_PALETTE, MAX_CUES, MAX_MAPS, MAX_STR = 128, 32, 24, 8, 64, 32, 512
FIELDS = ("format", "version", "id", "video", "width", "height", "fps", "frames", "beats", "bpm", "duration_s",
          "downbeat_frame", "loop_closure", "seam", "alpha", "alpha_premultiplied", "color", "codec", "video_sha256",
          "video_bytes", "tags", "palette", "cue_points", "control_maps", "motion", "vision", "beatmap", "bpm_entered", "beats_entered", "bpm_source", "thumbnail", "provenance")
# Optional fields added after v1 shipped (FORMAT.md "Long clips"). They are not in FIELDS: an old reader keeps them as
# unknown keys, a new reader cleans them here and drops a bad value instead of refusing the clip.
OPTIONAL_FIELDS = ("kind", "playback")
KINDS = ("loop", "long")                      # absent = "loop", the beat loop every older clip is
PLAYBACK_MODES = ("loop", "once_hold", "once_next")
VERDICTS = ("match", "close", "different")
_HEX = re.compile(r"#[0-9a-fA-F]{6}")
_SHA = re.compile(r"[0-9a-fA-F]{64}")
_NAME = re.compile(r"[A-Za-z0-9._-]+")
_METRIC = re.compile(r"[a-z0-9_]{1,32}")
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
_PROV_STR = ("program", "preset", "code_version", "source_hash", "source_name", "closure_detail")
_PROV_OBJ = ("extra", "cutout", "control_maps")
ORIGINS = ("made", "owned", "external")   # provenance.origin; absent means unknown. Each is also the clip's tag.
MAX_CREDIT = 200


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _int_in(raw: dict, key: str, lo: int, hi: int, default: Any = ...) -> int:
    v = raw.get(key, default)
    if v is ...:
        raise ValueError(f"{key}: required")
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if not (isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi):
        raise ValueError(f"{key}: must be a whole number from {lo} to {hi}, got {v!r}")
    return v


def reserved_stem(name: str) -> bool:
    """True if the part of `name` before its first dot is a Windows device name (con, nul, com1 ...)."""
    return name.split(".", 1)[0].lower() in _RESERVED


def clean_name(v: Any, key: str = "name") -> str:
    """A bare file name: [A-Za-z0-9._-], no slashes, not ending in a dot, no Windows reserved stem."""
    if not isinstance(v, str) or not v or len(v) > MAX_NAME or not _NAME.fullmatch(v):
        raise ValueError(f"{key}: must be a bare file name of letters, digits, '.', '_' or '-' "
                         f"(at most {MAX_NAME} characters), got {v!r}")
    if v.endswith(".") or reserved_stem(v):
        raise ValueError(f"{key}: {v!r} is not a safe Windows file name")
    return v


def _enum(raw: dict, key: str, allowed: tuple) -> str:
    v = raw.get(key)
    if v not in allowed:
        raise ValueError(f"{key}: must be one of {allowed}, got {v!r}")
    return v


def clean_tags(raw: Any) -> list:
    """Tags cleaned the way a sidecar keeps them: stripped, lowercase, at most MAX_TAG_LEN characters, no repeats,
    at most MAX_TAGS. Anything that is not a list gives []."""
    v = raw
    out: list = []
    for t in v if isinstance(v, list) else []:
        if isinstance(t, str):
            t = t.strip().lower()
            if t and len(t) <= MAX_TAG_LEN and t == t.strip() and t not in out:
                out.append(t)
    return out[:MAX_TAGS]


_tags = clean_tags       # the old private name, kept so nothing else breaks


def _palette(v: Any) -> list:
    out = [c.lower() for c in v if isinstance(c, str) and _HEX.fullmatch(c)] if isinstance(v, list) else []
    return out[:MAX_PALETTE]


def _cues(v: Any, beats: float) -> list:
    out = []
    for c in v if isinstance(v, list) else []:
        if not isinstance(c, dict):
            continue
        n, b = c.get("name"), c.get("beat")
        if isinstance(n, str) and _num(b) and 0 <= b < beats:
            n = n.strip()[:32].strip()
            if n:
                out.append({"name": n, "beat": b})
    out.sort(key=lambda c: c["beat"])
    return out[:MAX_CUES]


def _maps(v: Any) -> dict:
    out = {}
    for k, p in (v.items() if isinstance(v, dict) else []):
        if isinstance(k, str):
            k = k.strip()[:32].strip()
            if k and len(out) < MAX_MAPS:
                try:
                    out[k] = clean_name(p, "control_maps")
                except ValueError:
                    pass
    return out


def clean_credit(text: Any) -> str:
    """A credit or source line (an artist name or a URL): control characters become spaces, whitespace collapsed,
    at most MAX_CREDIT characters. Anything that is not text gives ""."""
    if not isinstance(text, str):
        return ""
    t = "".join(" " if ord(c) < 32 or ord(c) == 127 else c for c in text)
    return " ".join(t.split())[:MAX_CREDIT].strip()


def check_origin(origin: Any) -> str:
    """One of ORIGINS, or ValueError naming them."""
    if origin not in ORIGINS:
        raise ValueError(f"origin must be one of {', '.join(ORIGINS)}, got {origin!r}")
    return origin


def origin_of(data: dict) -> Optional[str]:
    """provenance.origin of a sidecar dict, None when unknown."""
    p = data.get("provenance") if isinstance(data, dict) else None
    o = p.get("origin") if isinstance(p, dict) else None
    return o if o in ORIGINS else None


def origin_fields(origin: Optional[str], credit: Optional[str] = None) -> dict:
    """The provenance keys for an origin (checked) and a credit (cleaned); {} for neither."""
    out = {}
    if origin is not None:
        out["origin"] = check_origin(origin)
    cr = clean_credit(credit)
    if cr:
        out["credit"] = cr
    return out


def with_origin_tag(tags: list, origin: Optional[str]) -> list:
    """tags without any origin tag, with `origin` (when given) first, so the tag cap can never drop it."""
    return ([origin] if origin else []) + [t for t in tags if t not in ORIGINS]


def set_origin(data: dict, origin: str, credit: Optional[str] = None) -> dict:
    """A validated copy of a sidecar with provenance.origin set and exactly one origin tag. credit None keeps the
    current credit, "" removes it, any other text replaces it. Raises ValueError for an unknown origin."""
    check_origin(origin)
    out = validate(data)
    prov = dict(out["provenance"])
    prov["origin"] = origin
    if credit is not None:
        cr = clean_credit(credit)
        if cr:
            prov["credit"] = cr
        else:
            prov.pop("credit", None)
    out["provenance"] = prov
    out["tags"] = with_origin_tag(out["tags"], origin)
    return validate(out)


MOTION_SOURCES = ("estimated", "supplied", "default", "measured")
MAX_PEAKS = 64


def _motion(v: Any, frames: int) -> Optional[dict]:
    """The additive `motion` field (loopkit.tempo.motion_block): what was read from the picture. None when absent.
    Bad values are a ValueError (a hand-edited file should say what is wrong rather than be half read)."""
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ValueError(f"motion: must be an object or null, got {type(v).__name__}")
    src = v.get("source")
    if src not in MOTION_SOURCES:
        raise ValueError(f"motion.source: must be one of {MOTION_SOURCES}, got {src!r}")
    out: dict = {"source": src}
    m = v.get("method")
    if m is not None:
        if not (isinstance(m, str) and _METRIC.fullmatch(m.replace("-", "_"))):
            raise ValueError(f"motion.method: must be a short name, got {m!r}")
        out["method"] = m
    for k in ("bpm", "raw_bpm", "beats"):
        x = v.get(k)
        if x is not None and not (_num(x) and 0 < x <= MAX_BEATS):
            raise ValueError(f"motion.{k}: must be a positive number or null, got {x!r}")
        out[k] = x
    for k in ("confidence", "phase_strength"):
        x = v.get(k, 0.0)
        if not (_num(x) and 0.0 <= x <= 1.0):
            raise ValueError(f"motion.{k}: must be from 0 to 1, got {x!r}")
        out[k] = x
    x = v.get("phase_offset_beats", 0.0)
    if not (_num(x) and 0.0 <= x < 1.0):
        raise ValueError(f"motion.phase_offset_beats: must be from 0 up to 1, got {x!r}")
    out["phase_offset_beats"] = x
    pk = v.get("peak_frames", [])
    if not (isinstance(pk, list) and len(pk) <= MAX_PEAKS and all(
            isinstance(f, int) and not isinstance(f, bool) and 0 <= f < frames for f in pk)):
        raise ValueError(f"motion.peak_frames: must be up to {MAX_PEAKS} frame numbers inside the clip")
    out["peak_frames"] = list(pk)
    return out


VISION_BACKENDS = ("local", "agy")
VISION_STATUSES = ("ok", "failed", "skipped")
VISION_KINDS = ("impact", "reveal", "transition", "peak", "loop-seam", "calm")
MAX_VISION_EVENTS = 64


def _vstr(v: Any, key: str, most: int) -> str:
    x = v.get(key, "")
    if not isinstance(x, str) or len(x) > most:
        raise ValueError(f"vision.{key}: must be text of at most {most} characters, got {x!r:.60}")
    return x


def _vision_event(e: Any, frames: int, where: str, beat: bool) -> dict:
    if not isinstance(e, dict):
        raise ValueError(f"vision.{where}: must be objects")
    f = e.get("frame")
    if not (isinstance(f, int) and not isinstance(f, bool) and 0 <= f < frames):
        raise ValueError(f"vision.{where}.frame: must be a frame number inside the clip, got {f!r}")
    t = e.get("t")
    if not (_num(t) and t >= 0):
        raise ValueError(f"vision.{where}.t: must be a time in seconds, got {t!r}")
    if e.get("kind") not in VISION_KINDS:
        raise ValueError(f"vision.{where}.kind: must be one of {VISION_KINDS}, got {e.get('kind')!r}")
    s = e.get("strength")
    if not (_num(s) and 0.0 <= s <= 1.0):
        raise ValueError(f"vision.{where}.strength: must be from 0 to 1, got {s!r}")
    out = {"t": t, "frame": f, "label": _vstr(e, "label", 80), "kind": e["kind"], "strength": s,
           "refined": bool(e.get("refined", False))}
    tm_ = e.get("t_model")
    if tm_ is not None:
        if not (_num(tm_) and tm_ >= 0):
            raise ValueError(f"vision.{where}.t_model: must be a time in seconds, got {tm_!r}")
        out["t_model"] = tm_
    if beat:
        for k in ("beat_pos", "offset_beats", "offset_ms"):
            if not _num(e.get(k)):
                raise ValueError(f"vision.{where}.{k}: must be a number, got {e.get(k)!r}")
            out[k] = e[k]
        sn = e.get("snap")
        if not (isinstance(sn, int) and not isinstance(sn, bool)):
            raise ValueError(f"vision.{where}.snap: must be a whole number, got {sn!r}")
        out["snap"] = sn
    return out


BPM_SOURCES = ("entered", "estimated", "key-points")
_BM_NUM = ("t", "beat_pos", "snap_beat", "residual_ms", "snap_half", "snap_bar", "residual_half_ms", "residual_bar_ms")


def _beatmap(v: Any, frames: int) -> Optional[dict]:
    """The additive `beatmap` field (loopkit.beatmap): the clip's key points on its tempo grid, for beat-warp playback."""
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ValueError(f"beatmap: must be an object or null, got {type(v).__name__}")
    for k in ("bpm", "offset_beats"):
        if not _num(v.get(k)):
            raise ValueError(f"beatmap.{k}: must be a number, got {v.get(k)!r}")
    if not (_num(v.get("beats")) and v["beats"] > 0):
        raise ValueError(f"beatmap.beats: must be a positive number, got {v.get('beats')!r}")
    pts = v.get("points")
    if not isinstance(pts, list) or len(pts) > MAX_VISION_EVENTS:
        raise ValueError(f"beatmap.points: must be a list of up to {MAX_VISION_EVENTS} points")
    out_pts = []
    for p in pts:
        if not isinstance(p, dict):
            raise ValueError("beatmap.points: must be objects")
        f = p.get("frame")
        if not (isinstance(f, int) and not isinstance(f, bool) and 0 <= f < frames):
            raise ValueError(f"beatmap.points.frame: must be a frame number inside the clip, got {f!r}")
        q = {"frame": f}
        for k in _BM_NUM:
            if not _num(p.get(k)):
                raise ValueError(f"beatmap.points.{k}: must be a number, got {p.get(k)!r}")
            q[k] = p[k]
        s_ = p.get("strength")
        if not (_num(s_) and 0 <= s_ <= 1):
            raise ValueError(f"beatmap.points.strength: must be from 0 to 1, got {s_!r}")
        q["strength"] = s_
        q["label"] = _vstr(p, "label", 60)
        if p.get("kind") not in VISION_KINDS:
            raise ValueError(f"beatmap.points.kind: must be one of {VISION_KINDS}, got {p.get('kind')!r}")
        q["kind"] = p["kind"]
        out_pts.append(q)
    out = {"method": _vstr(v, "method", 32) or "beatmap-v1", "source": _vstr(v, "source", 16), "backend": _vstr(v, "backend", 16),
           "bpm": v["bpm"], "beats": v["beats"], "offset_beats": v["offset_beats"], "confirmed": bool(v.get("confirmed", False)),
           "points": out_pts}
    for k in ("median_abs_residual_ms", "max_abs_residual_ms"):
        if v.get(k) is not None:
            if not _num(v[k]):
                raise ValueError(f"beatmap.{k}: must be a number or null")
            out[k] = v[k]
    if v.get("grid_ok") is not None:
        out["grid_ok"] = bool(v["grid_ok"])
    t = v.get("tempo")
    if t is not None:
        if not isinstance(t, dict):
            raise ValueError("beatmap.tempo: must be an object or null")
        out["tempo"] = {"beats": t.get("beats"), "bpm": t.get("bpm"), "confidence": t.get("confidence"), "points": t.get("points"),
                        "usable": bool(t.get("usable")), "reason": _vstr(t, "reason", 200)}
    return out


def _vision(v: Any, frames: int, nested: bool = False) -> Optional[dict]:
    """The additive `vision` field (loopkit.vision.vision_block): a vision model's labelled key events of the clip, their
    positions on the clip's beat grid and the anchor event a player may lock the music's beat to. None when absent."""
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ValueError(f"vision: must be an object or null, got {type(v).__name__}")
    if v.get("backend") not in VISION_BACKENDS:
        raise ValueError(f"vision.backend: must be one of {VISION_BACKENDS}, got {v.get('backend')!r}")
    if v.get("status") not in VISION_STATUSES:
        raise ValueError(f"vision.status: must be one of {VISION_STATUSES}, got {v.get('status')!r}")
    out: dict = {"status": v["status"], "backend": v["backend"], "method": _vstr(v, "method", 32) or "vision-v1",
                 "model": _vstr(v, "model", 120), "title": _vstr(v, "title", 120), "description": _vstr(v, "description", 400),
                 "note": _vstr(v, "note", 240)}
    tags = v.get("tags", [])
    if not (isinstance(tags, list) and len(tags) <= MAX_TAGS and all(isinstance(t, str) and len(t) <= 64 for t in tags)):
        raise ValueError(f"vision.tags: must be up to {MAX_TAGS} short words")
    out["tags"] = list(tags)
    for k, where, beat in (("events", "events", False), ("beat_events", "beat_events", True)):
        lst = v.get(k, [])
        if not (isinstance(lst, list) and len(lst) <= MAX_VISION_EVENTS):
            raise ValueError(f"vision.{k}: must be a list of up to {MAX_VISION_EVENTS} events")
        out[k] = [_vision_event(e, frames, where, beat) for e in lst]
    bpm, lat = v.get("bpm"), v.get("latency_s", 0.0)
    if bpm is not None and not (_num(bpm) and 0 < bpm <= MAX_BEATS):
        raise ValueError(f"vision.bpm: must be a positive number or null, got {bpm!r}")
    if not (_num(lat) and lat >= 0):
        raise ValueError(f"vision.latency_s: must be a number of seconds, got {lat!r}")
    out["bpm"], out["latency_s"] = bpm, lat
    if not nested:
        o = v.get("other")
        out["other"] = None if o is None else _vision(o, frames, True)
        if out["other"] is None:
            del out["other"]
        g = v.get("agreement")
        if g is not None:
            if not (isinstance(g, dict) and all(isinstance(g.get(k), int) and not isinstance(g.get(k), bool) and g[k] >= 0
                                                for k in ("compared", "within_0_25s", "within_0_5s"))
                    and (g.get("median_dt_s") is None or (_num(g["median_dt_s"]) and g["median_dt_s"] >= 0))
                    and isinstance(g.get("same_anchor"), bool)):
                raise ValueError("vision.agreement: must be {compared, within_0_25s, within_0_5s, median_dt_s, same_anchor}")
            out["agreement"] = {k: g[k] for k in ("compared", "within_0_25s", "within_0_5s", "median_dt_s", "same_anchor")}
    elif v.get("other") is not None or v.get("agreement") is not None:
        raise ValueError("vision.other: cannot hold another result")
    a = v.get("anchor")
    if a is None:
        out["anchor"] = None
    else:
        base = _vision_event(dict(a, strength=a.get("strength")) if isinstance(a, dict) else a, frames, "anchor", False)
        ph, cf, bp = a.get("phase_beats"), a.get("confidence"), a.get("beat_pos")
        if not (_num(ph) and 0.0 <= ph < 1.0):
            raise ValueError(f"vision.anchor.phase_beats: must be from 0 up to 1, got {ph!r}")
        if not (_num(cf) and 0.0 <= cf <= 1.0):
            raise ValueError(f"vision.anchor.confidence: must be from 0 to 1, got {cf!r}")
        if not _num(bp):
            raise ValueError(f"vision.anchor.beat_pos: must be a number, got {bp!r}")
        base.pop("refined", None)
        out["anchor"] = dict(base, beat_pos=bp, phase_beats=ph, confidence=cf)
    return out


def _prov(v: Any) -> dict:
    v = v if isinstance(v, dict) else {}
    out: dict = {k: (v[k] if isinstance(v.get(k), str) and len(v[k]) <= MAX_STR else None) for k in _PROV_STR}
    s = v.get("seed")
    out["seed"] = s if (isinstance(s, int) and not isinstance(s, bool)) or (isinstance(s, str) and len(s) <= 64) else None
    c = v.get("created")
    try:
        datetime.fromisoformat(c)
    except (TypeError, ValueError):
        c = None
    out["created"] = c
    # where the clip came from: only a known origin and a non-empty credit are kept, absent stays absent (unknown)
    if v.get("origin") in ORIGINS:
        out["origin"] = v["origin"]
    cr = clean_credit(v.get("credit")) if isinstance(v.get("credit"), str) else ""
    if cr:
        out["credit"] = cr
    # free-form objects kept only if plain JSON: "extra" (producer data such as a scene name and engine parameters),
    # "cutout" (how background removal was done) and "control_maps" (per map: the model and settings that made it)
    for key in _PROV_OBJ:
        ex = v.get(key)
        if isinstance(ex, dict):
            try:
                out[key] = json.loads(json.dumps(ex, allow_nan=False))
            except (TypeError, ValueError):
                pass
    return out


def _seam(v: Any) -> Optional[dict]:
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ValueError(f"seam: must be an object or null, got {v!r}")
    m = v.get("metric")
    if not (isinstance(m, str) and _METRIC.fullmatch(m)):
        raise ValueError(f"seam: metric must be a short lowercase name, got {m!r}")
    out: dict = {"metric": m}
    for k in ("score", "accel"):
        x = v.get(k)
        if x is not None and not (_num(x) and x >= 0):
            raise ValueError(f"seam: {k} must be a number >= 0 or null, got {x!r}")
        out[k] = x
    st = v.get("stall", False)
    if not isinstance(st, bool):
        raise ValueError(f"seam: stall must be true or false, got {st!r}")
    out["stall"] = st
    return out


def _natural(v: Any) -> Optional[dict]:
    """The natural-loop record of a long clip (loopkit.natural), or None when it is missing or broken."""
    if not isinstance(v, dict) or v.get("verdict") not in VERDICTS:
        return None
    out: dict = {"verdict": v["verdict"]}
    for k in ("score", "accel", "wrap"):
        x = v.get(k)
        out[k] = x if _num(x) and x >= 0 else None
    out["stall"] = v.get("stall") is True
    cf = v.get("crossfade_frames", 0)
    out["crossfade_frames"] = cf if isinstance(cf, int) and not isinstance(cf, bool) and 0 <= cf <= MAX_FRAMES else 0
    return out


def _playback(v: Any, kind: str) -> dict:
    """How a clip wants to be played: mode (PLAYBACK_MODES), protect (play to the end before an automatic driver may
    replace it) and natural_loop. Each bad part falls back to the default for the kind."""
    v = v if isinstance(v, dict) else {}
    long = kind == "long"
    mode = v.get("mode")
    prot = v.get("protect")
    return {"mode": mode if mode in PLAYBACK_MODES else ("once_hold" if long else "loop"),
            "protect": prot if isinstance(prot, bool) else long,
            "natural_loop": _natural(v.get("natural_loop"))}


def kind_of(data: dict) -> str:
    """"long" for a whole video kept at its own length, "loop" (the default) for a beat loop."""
    k = data.get("kind") if isinstance(data, dict) else None
    return k if k in KINDS else "loop"


def playback_of(data: dict) -> dict:
    """The cleaned playback object of a sidecar dict (defaults for its kind when absent)."""
    return _playback(data.get("playback") if isinstance(data, dict) else None, kind_of(data))


def _color(v: Any, codec: str) -> dict:
    out = {"space": "bt709", "range": "limited" if codec == "h264_intra" else "full", "transfer": "srgb"}
    if v is None:
        return out
    if not isinstance(v, dict):
        raise ValueError(f"color: must be an object, got {v!r}")
    for k, allowed in (("space", ("bt709",)), ("range", RANGES), ("transfer", ("srgb",))):
        if k in v:
            if v[k] not in allowed:
                raise ValueError(f"color: {k} must be one of {allowed}, got {v[k]!r}")
            out[k] = v[k]
    return out


def _uuid(raw: dict) -> str:
    v = raw.get("id")
    try:
        return str(uuid.UUID(v))
    except (AttributeError, TypeError, ValueError):
        raise ValueError(f"id: must be a UUID string, got {v!r}") from None


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def new_sidecar(*, video: str, width: int, height: int, fps: Any, frames: int, beats: float, codec: str,
                loop_closure: str = "exact", alpha: str = "none", alpha_premultiplied: bool = False,
                seam: Optional[dict] = None, downbeat_frame: int = 0, color: Optional[dict] = None,
                video_sha256: Optional[str] = None, video_bytes: Optional[int] = None, tags: Optional[list] = None,
                palette: Optional[list] = None, cue_points: Optional[list] = None, control_maps: Optional[dict] = None, motion: Optional[dict] = None, vision: Optional[dict] = None,
                provenance: Optional[dict] = None, thumbnail: Optional[str] = None,
                id: Optional[str] = None, kind: Optional[str] = None, playback: Optional[dict] = None) -> dict:
    """Build a sidecar dict with defaults filled in (fresh UUID4 id, created = now) and return it validated.
    `kind` "long" (a whole video) also writes a `playback` object (FORMAT.md "Long clips"); a beat loop writes
    neither unless `playback` is given, so its sidecar is exactly what older versions wrote."""
    prov = dict(provenance or {})
    prov.setdefault("created", now_iso())
    raw = {"format": FORMAT, "version": VERSION, "id": id or str(uuid.uuid4()), "video": video,
           "width": width, "height": height, "fps": fps, "frames": frames, "beats": beats,
           "downbeat_frame": downbeat_frame, "loop_closure": loop_closure, "seam": seam, "alpha": alpha,
           "alpha_premultiplied": alpha_premultiplied, "color": color, "codec": codec,
           "video_sha256": video_sha256, "video_bytes": video_bytes, "tags": tags or [],
           "palette": palette or [], "cue_points": cue_points or [], "control_maps": control_maps or {},
           "thumbnail": thumbnail, "provenance": prov}
    if motion:
        raw["motion"] = motion
    if vision:
        raw["vision"] = vision
    if kind is not None:
        raw["kind"] = kind
    if playback is not None or kind == "long":
        raw["playback"] = playback or {}
    return validate(raw)


def _validate(raw: Any) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("sidecar must be a JSON object")
    if raw.get("format") != FORMAT:
        raise ValueError(f"format: expected {FORMAT!r}, got {raw.get('format')!r}")
    ver = raw.get("version")
    if not (isinstance(ver, int) and not isinstance(ver, bool) and ver >= 1):
        raise ValueError(f"version: must be a whole number >= 1, got {ver!r}")
    if ver > VERSION:
        raise ValueError(f"version: {ver} is newer than this reader ({VERSION})")
    out: dict = {"format": FORMAT, "version": ver, "id": _uuid(raw)}
    codec = raw.get("codec")
    if codec not in CODECS:
        raise ValueError(f"codec: must be one of {CODECS}, got {codec!r}")
    video = clean_name(raw.get("video"), "video")
    if not video.lower().endswith(codec_ext(codec)):
        raise ValueError(f"video: {video!r} must end in {codec_ext(codec)} for codec {codec}")
    out["video"] = video
    out["width"] = _int_in(raw, "width", MIN_DIM, MAX_DIM)
    out["height"] = _int_in(raw, "height", MIN_DIM, MAX_DIM)
    m = 2 if codec == "h264_intra" else 4
    if out["width"] % m or out["height"] % m:
        raise ValueError(f"width and height: {codec} needs sizes {'even' if m == 2 else 'divisible by 4'}, "
                         f"got {out['width']}x{out['height']}")
    fps = _beats.fps_fraction(raw.get("fps")) if "fps" in raw else None
    if fps is None:
        raise ValueError("fps: required")
    out["fps"] = {"num": fps.numerator, "den": fps.denominator}
    out["frames"] = _int_in(raw, "frames", 1, MAX_FRAMES)
    b = raw.get("beats")
    if not (_num(b) and 0 < b <= MAX_BEATS):
        raise ValueError(f"beats: must be a positive number up to {MAX_BEATS}, got {b!r}")
    out["beats"] = int(b) if float(b).is_integer() else b
    out["bpm"] = round(_beats.derived_bpm(out["frames"], out["beats"], fps), 6)
    out["duration_s"] = round(float(out["frames"] / fps), 6)
    out["downbeat_frame"] = _int_in(raw, "downbeat_frame", 0, out["frames"] - 1, 0)
    out["loop_closure"] = _enum(raw, "loop_closure", CLOSURES)
    out["seam"] = _seam(raw.get("seam"))
    out["alpha"] = _enum(raw, "alpha", ALPHAS)
    apm = raw.get("alpha_premultiplied", False)
    if not isinstance(apm, bool):
        raise ValueError(f"alpha_premultiplied: must be true or false, got {apm!r}")
    out["alpha_premultiplied"] = apm
    out["color"] = _color(raw.get("color"), codec)
    out["codec"] = codec
    h = raw.get("video_sha256")
    if h is not None and not (isinstance(h, str) and _SHA.fullmatch(h)):
        raise ValueError(f"video_sha256: must be 64 hex characters or null, got {h!r}")
    out["video_sha256"] = None if h is None else h.lower()
    out["video_bytes"] = None if raw.get("video_bytes") is None else _int_in(raw, "video_bytes", 0, 2 ** 53)
    out["tags"] = _tags(raw.get("tags"))
    out["palette"] = _palette(raw.get("palette"))
    out["cue_points"] = _cues(raw.get("cue_points"), out["beats"])
    out["control_maps"] = _maps(raw.get("control_maps"))
    motion = _motion(raw.get("motion"), out["frames"])
    if motion is not None:
        out["motion"] = motion
    vision = _vision(raw.get("vision"), out["frames"])
    if vision is not None:
        out["vision"] = vision
    bmap = _beatmap(raw.get("beatmap"), out["frames"])
    if bmap is not None:
        out["beatmap"] = bmap
    for k in ("bpm_entered", "beats_entered"):
        if raw.get(k) is not None:
            if not (_num(raw[k]) and 0 < raw[k] <= MAX_BEATS * 1000):
                raise ValueError(f"{k}: must be a positive number or null, got {raw[k]!r}")
            out[k] = raw[k]
    if raw.get("bpm_source") is not None:
        if raw["bpm_source"] not in BPM_SOURCES:
            raise ValueError(f"bpm_source: must be one of {BPM_SOURCES}, got {raw['bpm_source']!r}")
        out["bpm_source"] = raw["bpm_source"]
    th = raw.get("thumbnail")
    out["thumbnail"] = None if th is None else clean_name(th, "thumbnail")
    out["provenance"] = _prov(raw.get("provenance"))
    if raw.get("kind") in KINDS:                    # optional (FORMAT.md "Long clips"): a bad value is dropped
        out["kind"] = raw["kind"]
    if "playback" in raw and (isinstance(raw["playback"], dict) or out.get("kind") == "long"):
        out["playback"] = _playback(raw["playback"], out.get("kind", "loop"))
    for k, v in raw.items():
        if k not in FIELDS and k not in OPTIONAL_FIELDS:
            if not isinstance(k, str):
                raise ValueError(f"unknown field name {k!r} must be a string")
            try:
                out[k] = json.loads(json.dumps(v, allow_nan=False))
            except (TypeError, ValueError) as e:
                raise ValueError(f"{k}: unknown field is not plain JSON ({e})") from None
    if len(json.dumps(out, ensure_ascii=False).encode("utf-8")) > MAX_BYTES:
        raise ValueError(f"sidecar too large (over {MAX_BYTES} bytes)")
    return out


def validate(raw: Any) -> dict:
    """Return a cleaned copy of `raw`. Raises ValueError (naming the field) on a bad required field."""
    try:
        return _validate(raw)
    except RecursionError:
        raise ValueError("sidecar is nested too deeply") from None


def load(path) -> dict:
    """Read and validate a sidecar file. Any problem (unreadable, too large, bad JSON, bad field) is a ValueError."""
    try:
        if os.path.getsize(path) > MAX_BYTES:
            raise ValueError(f"{path}: too large (over {MAX_BYTES} bytes)")
        with open(path, "r", encoding="utf-8-sig") as f:
            raw = json.load(f)
        return validate(raw)
    except ValueError as e:  # includes JSONDecodeError and UnicodeDecodeError
        raise ValueError(str(e) if str(path) in str(e) else f"{path}: {e}") from None
    except (OSError, RecursionError, MemoryError) as e:
        raise ValueError(f"{path}: {type(e).__name__}: {e}") from None


def save(path, data: dict) -> dict:
    """Validate then write atomically (temp file, then os.replace, retried on PermissionError). Returns what was written."""
    clean = validate(data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(clean, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        for i in range(10):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if i == 9:
                    raise
                time.sleep(0.05)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return clean


def fingerprint(path, chunk: int = 1 << 20) -> Tuple[str, int]:
    """(sha256 hex, size in bytes) of a file, read in chunks."""
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            n += len(b)
    return h.hexdigest(), n
