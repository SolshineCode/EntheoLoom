"""Bake recipes, target presets, variant expansion, and Stage compositor plan builders. Pure Python, no GL.

A BakeRecipe describes one looping video scene to bake offline through Stage's own compositor (`stage.render.Compositor`)
and encoder (`loopkit.encode.LoopWriter`). Four recipe kinds are supported:

  model    a 3D `.glb` model with an optional skin clip and a periodic camera move
  fly      a tileable 3D fly-through world (`fly=1`) with an optional skin and periodic flight path
  morph    an A-to-B morph pair using Stage's `morph` transition reveal (roundtrip loop or one-way)
  chapter  a themed-show chapter or Stage show deck (sequence of multi-layer scenes with transitions)

Every recipe carries a deterministic `recipe_key()` (SHA-256 over the fields that determine pixels) so the bake queue
can skip finished items safely across restarts.
"""
import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from loopkit import encode as _lk_enc
from loopkit import library as _lk_lib
from loopkit import sidecar as _lk_sc
from stage import effects as _fx
from stage import meshes as _meshes
from stage.lean import profile as _lean_profile

BAKE_VERSION = 1

_V11 = _lean_profile.get_preset("venue11")
_LGEN = _lean_profile.get_preset("lean-generic")

PRESETS: Dict[str, dict] = {
    "venue11": {
        "size": tuple(_V11.output_size or (854, 480)),
        "fps": int(_V11.fps_cap or 30),
        "codec": "auto",
        "beats": 8,
        "bpm": 120.0,
    },
    "lean-generic": {
        "size": tuple(_LGEN.output_size or (960, 540)),
        "fps": int(_LGEN.fps_cap or 30),
        "codec": "auto",
        "beats": 8,
        "bpm": 120.0,
    },
    "hd720": {"size": (1280, 720), "fps": 30, "codec": "auto", "beats": 8, "bpm": 120.0},
}

RECIPE_KINDS = ("model", "fly", "morph", "chapter", "scene")
CAMERA_MOVES = ("orbit", "hero_tilt", "low_sweep", "wobble_spin", "top_down")
FLY_MOVES = ("cruise", "banked", "weave", "barrel_roll")
MORPH_MODES = ("roundtrip", "ab")
CHAPTER_TRANSITIONS = ("cut", "fade", "iris", "aperture", "dive", "morph", "soup")

_MODEL_DEFAULTS = {p.name: float(p.default) for p in _fx.MODEL["params"]}
_DEFAULT_DRAW_VALUES = {"scale": 1.0, "x": 0.0, "y": 0.0, "rotate": 0.0}
_CC0_TOKENS = frozenset({"cc0", "cc0-1.0", "cc0 1.0", "public-domain", "public domain", "pd", "unlicense"})
_NC_TOKENS = frozenset({"nc", "non-commercial", "noncommercial"})


def _clean_str(val: Any, limit: int = 200) -> str:
    if not isinstance(val, str):
        return ""
    cleaned = "".join(" " if ord(c) < 32 or ord(c) == 127 else c for c in val)
    return " ".join(cleaned.split())[:limit].strip()


def _num(val: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    f = float(val)
    if not (lo <= f <= hi):
        raise ValueError(f"{name} must be between {lo} and {hi}, got {val!r}")
    return f


def _split_licence_tokens(licence: str) -> List[str]:
    """Split a licence identifier into lowercase tokens on hyphens, underscores, slashes and spaces (no regex)."""
    out: List[str] = []
    cur: List[str] = []
    for ch in licence.lower():
        if ch in ("-", "_", "/", " ", "(", ")", ",", ";"):
            if cur:
                out.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


def licence_flags(licence: Optional[str], commercial: Optional[bool] = None) -> Dict[str, Any]:
    """Structured licence flags from an explicit licence identifier and optional commercial boolean."""
    lic = _clean_str(licence, 120) if isinstance(licence, str) else ""
    low = lic.lower()
    cc0 = low in _CC0_TOKENS
    tokens = set(_split_licence_tokens(lic))
    has_nc = bool(tokens & _NC_TOKENS)
    if commercial is False or has_nc:
        non_commercial = True
        comm_out: Optional[bool] = False
    elif commercial is True:
        non_commercial = False
        comm_out = True
    elif cc0:
        non_commercial = False
        comm_out = True
    else:
        non_commercial = False
        comm_out = None
    return {
        "licence": lic or "unknown",
        "cc0": cc0,
        "non_cc0": not cc0,
        "commercial": comm_out,
        "non_commercial": non_commercial,
    }


def normalize_credits(raw: Any) -> List[dict]:
    """Normalize a list of credit dicts or strings into plain JSON credit records."""
    if not raw:
        return []
    if isinstance(raw, (str, dict)):
        raw = [raw]
    out: List[dict] = []
    for item in raw if isinstance(raw, (list, tuple)) else []:
        if isinstance(item, str):
            line = _clean_str(item, _lk_sc.MAX_CREDIT)
            if line:
                out.append({
                    "asset": "",
                    "author": line,
                    "source": "",
                    "licence": "",
                    "commercial": None,
                    "notes": "",
                })
        elif isinstance(item, dict):
            asset = _clean_str(item.get("asset", ""), 120)
            author = _clean_str(item.get("author", ""), 160)
            source = _clean_str(item.get("source", ""), 200)
            lic = _clean_str(item.get("licence", item.get("license", "")), 120)
            notes = _clean_str(item.get("notes", ""), 200)
            comm = item.get("commercial")
            if comm is not None and not isinstance(comm, bool):
                comm = None
            if any((asset, author, source, lic, notes)):
                out.append({
                    "asset": asset,
                    "author": author,
                    "source": source,
                    "licence": lic,
                    "commercial": comm,
                    "notes": notes,
                })
    return out


def align_size(size: Tuple[int, int], codec: str) -> Tuple[int, int]:
    """Align `(w, h)` down to the codec's block multiple (4 for HAP codecs, 2 for h264_intra)."""
    if not (isinstance(size, (tuple, list)) and len(size) == 2):
        raise ValueError(f"size must be (width, height), got {size!r}")
    w, h = size
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (w, h)):
        raise ValueError(f"size must be whole numbers, got {size!r}")
    if w < 4 or h < 4 or w > _lk_enc.MAX_DIM or h > _lk_enc.MAX_DIM:
        raise ValueError(f"size out of range: {w}x{h}")
    if codec not in _lk_enc.CODECS:
        raise ValueError(f"unknown codec {codec!r}, expected one of {_lk_enc.CODECS}")
    mult = 2 if codec == "h264_intra" else 4
    aw = max(mult, (w // mult) * mult)
    ah = max(mult, (h // mult) * mult)
    return aw, ah


def choose_codec(requested: str = "auto", *, has_hap: bool = True, alpha: bool = False) -> str:
    """Select the output codec: prefer HAP for cheap decode, fall back to h264_intra when HAP is unavailable."""
    if requested == "auto":
        if has_hap:
            return "hap_alpha" if alpha else "hap"
        return "h264_intra"
    if requested not in _lk_enc.CODECS:
        raise ValueError(f"unknown codec {requested!r}, expected 'auto' or one of {_lk_enc.CODECS}")
    return requested


def frame_count(beats: float, bpm: float, fps: int) -> int:
    """Whole frame count for a loop of `beats` beats at `bpm` and `fps`."""
    b = _num(beats, "beats", 0.25, 4096.0)
    t = _num(bpm, "bpm", 20.0, 400.0)
    if isinstance(fps, bool) or not isinstance(fps, int) or not (1 <= fps <= 240):
        raise ValueError(f"fps must be a whole number from 1 to 240, got {fps!r}")
    return max(1, int(round(b * 60.0 / t * fps)))


def _clean_model_name(model: str) -> str:
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model name is required")
    m = model.strip()
    if m.startswith(_meshes.PREFIX):
        name = _meshes.model_name(m)
        if name is None:
            raise ValueError(f"bad model id {model!r}")
        return name
    _meshes.model_id(m)
    return m


def _clean_look(look: Optional[dict]) -> Dict[str, float]:
    if look is None:
        return {}
    if not isinstance(look, dict):
        raise ValueError("look must be a dict of model parameter overrides")
    specs = {p.name: p for p in _fx.MODEL["params"]}
    out: Dict[str, float] = {}
    for k, v in look.items():
        if k not in specs:
            raise ValueError(f"unknown model control {k!r}")
        p = specs[k]
        out[k] = float(p.clean(_num(v, k, p.lo, p.hi)))
    return out


def _validate_size(size: Any) -> Tuple[int, int]:
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError(f"size must be (width, height), got {size!r}")
    w, h = size
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (w, h)):
        raise ValueError(f"size must be whole numbers, got {size!r}")
    if w < 4 or h < 4 or w > _lk_enc.MAX_DIM or h > _lk_enc.MAX_DIM:
        raise ValueError(f"size out of range: {w}x{h}")
    return (w, h)


def _validate_source_id(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} is required")
    s = val.strip()
    if s.startswith(_meshes.PREFIX):
        _clean_model_name(s)
        return s
    if "\x00" in s or "/" in s or "\\" in s or ".." in s:
        raise ValueError(f"invalid {name} {val!r}")
    return s


def _validate_params(kind: str, params: Any) -> None:
    if not isinstance(params, dict):
        raise ValueError("params must be a dict")
    if kind == "model":
        _clean_model_name(params.get("model"))
        move = params.get("camera_move")
        if move is not None and move not in CAMERA_MOVES:
            raise ValueError(f"unknown camera_move {move!r}, expected one of {CAMERA_MOVES}")
        if params.get("look") is not None:
            _clean_look(params["look"])
        if params.get("skin") is not None:
            _validate_source_id(params["skin"], "skin")
    elif kind == "fly":
        _clean_model_name(params.get("model"))
        if "axis" in params and params["axis"] is not None:
            axis = params["axis"]
            if isinstance(axis, bool) or not isinstance(axis, int) or axis not in (0, 1, 2):
                raise ValueError(f"axis must be 0 (Z), 1 (X), or 2 (Y), got {axis!r}")
        move = params.get("fly_move")
        if move is not None and move not in FLY_MOVES:
            raise ValueError(f"unknown fly_move {move!r}, expected one of {FLY_MOVES}")
        if "cycles" in params and params["cycles"] is not None:
            cycles = params["cycles"]
            if isinstance(cycles, bool) or not isinstance(cycles, int) or not (1 <= abs(cycles) <= 8):
                raise ValueError(f"cycles must be a non-zero whole number between -8 and 8, got {cycles!r}")
        if params.get("look") is not None:
            _clean_look(params["look"])
        if params.get("skin") is not None:
            _validate_source_id(params["skin"], "skin")
    elif kind == "morph":
        _validate_source_id(params.get("source_a"), "source_a")
        _validate_source_id(params.get("source_b"), "source_b")
        mode = params.get("mode")
        if mode is not None and mode not in MORPH_MODES:
            raise ValueError(f"unknown mode {mode!r}, expected one of {MORPH_MODES}")
    elif kind == "scene":
        scene_of(params, 64)            # whether its own length is enough is asked when it is drawn
    elif kind == "chapter":
        norm_scenes = _normalize_chapter_scenes(params.get("scenes"))
        for sc in norm_scenes:
            for lyr in sc["layers"]:
                _validate_source_id(lyr["clip_id"], "clip_id")
                if lyr.get("skin") is not None:
                    _validate_source_id(lyr["skin"], "skin")


def scene_of(params: dict, beats=16, bpm=120.0):
    """The stage.bake.scene.Scene a recipe of kind "scene" stands for. ValueError when it cannot be one."""
    from .scene import Scene
    known = ("scene", "room", "model", "colours", "layer", "calm", "facing", "glow", "way", "gesture", "edition", "values")
    if set(params) - set(known):
        raise ValueError(f"a scene does not know {sorted(set(params) - set(known))[0]!r}")
    if params.get("model"):
        _clean_model_name(params["model"])
    values = params.get("values") or {}
    if values:
        from ..mapping.room import clean_look
        values = clean_look(values)
    if beats != int(beats) or int(beats) % 4:
        raise ValueError("a scene lasts whole bars: 4, 8, 16, 32 beats and so on")
    return Scene(params.get("scene"), room=params.get("room", "front"), model=params.get("model", ""), colours=_num(params.get("colours", 0.0), "colours", 0.0, 1.0),
                 beats=int(beats), bpm=float(bpm), layer=params.get("layer", "whole"), calm=params.get("calm") is True, facing=params.get("facing") is True, glow=params.get("glow") is True, way=params.get("way", "front"), gesture=params.get("gesture", ""), values=values)


def _preset_defaults(preset: str, size=None, fps=None, beats=None, bpm=None, codec=None):
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}, expected one of {tuple(PRESETS)}")
    p = PRESETS[preset]
    sz = tuple(size) if size is not None else tuple(p["size"])
    if len(sz) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v < 4 for v in sz):
        raise ValueError(f"bad size {sz!r}")
    f = p["fps"] if fps is None else fps
    if isinstance(f, bool) or not isinstance(f, int) or not (1 <= f <= 240):
        raise ValueError(f"bad fps {f!r}")
    b = p["beats"] if beats is None else beats
    b = _num(b, "beats", 0.25, 4096.0)
    b = int(b) if float(b).is_integer() else b
    tempo = _num(p["bpm"] if bpm is None else bpm, "bpm", 20.0, 400.0)
    c = p["codec"] if codec is None else codec
    if c != "auto" and c not in _lk_enc.CODECS:
        raise ValueError(f"unknown codec {c!r}")
    return sz, f, b, tempo, c


@dataclass(frozen=True)
class BakeRecipe:
    kind: str
    title: str
    params: Dict[str, Any]
    size: Tuple[int, int] = (854, 480)
    fps: int = 30
    beats: float = 8
    bpm: float = 120.0
    codec: str = "auto"
    alpha: bool = False
    tags: Tuple[str, ...] = ("baked",)
    credits: Tuple[dict, ...] = ()
    licence: str = ""
    licence_notes: str = ""
    commercial: Optional[bool] = None
    origin: Optional[str] = None
    private: bool = False
    source_live_id: Optional[str] = None
    slug_hint: Optional[str] = None
    bake_version: int = BAKE_VERSION

    def __post_init__(self):
        if self.kind not in RECIPE_KINDS:
            raise ValueError(f"unknown recipe kind {self.kind!r}, expected one of {RECIPE_KINDS}")
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("recipe title is required")
        _validate_size(self.size)
        _validate_params(self.kind, self.params)
        if not isinstance(self.alpha, bool):
            raise ValueError("alpha must be true or false")
        if self.origin is not None:
            _lk_sc.check_origin(self.origin)
        if not isinstance(self.private, bool):
            raise ValueError("private must be true or false")
        if self.commercial is not None and not isinstance(self.commercial, bool):
            raise ValueError("commercial must be true, false, or null")
        if isinstance(self.bake_version, bool) or not isinstance(self.bake_version, int) or self.bake_version < 1:
            raise ValueError(f"bake_version must be a positive whole number, got {self.bake_version!r}")
        if self.codec != "auto" and self.codec not in _lk_enc.CODECS:
            raise ValueError(f"unknown codec {self.codec!r}")
        frame_count(self.beats, self.bpm, self.fps)

    def frames(self) -> int:
        return frame_count(self.beats, self.bpm, self.fps)

    def recipe_key(self) -> str:
        """Deterministic SHA-256 over every field that determines the baked pixels."""
        payload = {
            "kind": self.kind,
            "params": self.params,
            "size": list(self.size),
            "fps": self.fps,
            "beats": self.beats,
            "bpm": float(self.bpm),
            "codec": self.codec,
            "alpha": self.alpha,
            "bake_version": self.bake_version,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def slug_base(self) -> str:
        if self.slug_hint:
            return _lk_lib.slugify(self.slug_hint)
        parts = [self.title]
        if self.kind == "model":
            move = self.params.get("camera_move")
            if move:
                parts.append(str(move))
            skin = self.params.get("skin")
            if skin:
                parts.append(str(skin)[:12])
        elif self.kind == "fly":
            parts.append("fly")
            move = self.params.get("fly_move")
            if move:
                parts.append(str(move))
        elif self.kind == "morph":
            parts.append("morph")
        elif self.kind == "chapter":
            theme = self.params.get("theme")
            if theme:
                parts.insert(0, str(theme))
        parts.append("baked")
        return _lk_lib.slugify("-".join(parts))

    def required_models(self) -> List[str]:
        found: List[str] = []

        def _add_source(src):
            if isinstance(src, str) and src.startswith(_meshes.PREFIX):
                name = _meshes.model_name(src)
                if name and name not in found:
                    found.append(name)

        if self.kind in ("model", "fly"):
            m = self.params.get("model")
            if isinstance(m, str) and m not in found:
                found.append(m)
        elif self.kind == "morph":
            _add_source(self.params.get("source_a"))
            _add_source(self.params.get("source_b"))
        elif self.kind == "scene" and self.params.get("model"):
            found.append(self.params["model"])
        elif self.kind == "chapter":
            for sc in self.params.get("scenes") or ():
                for layer in sc.get("layers") or ():
                    _add_source(layer.get("clip_id"))
        return found

    def required_clips(self) -> List[str]:
        found: List[str] = []

        def _add_clip(cid):
            if isinstance(cid, str) and cid and not cid.startswith(("model:", "gen:", "live:")):
                if cid not in found:
                    found.append(cid)

        if self.kind in ("model", "fly"):
            _add_clip(self.params.get("skin"))
        elif self.kind == "morph":
            _add_clip(self.params.get("source_a"))
            _add_clip(self.params.get("source_b"))
        elif self.kind == "chapter":
            for sc in self.params.get("scenes") or ():
                for layer in sc.get("layers") or ():
                    _add_clip(layer.get("clip_id"))
                    _add_clip(layer.get("skin"))
        return found

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "title": self.title,
            "params": json.loads(json.dumps(self.params, allow_nan=False)),
            "size": list(self.size),
            "fps": self.fps,
            "beats": self.beats,
            "bpm": self.bpm,
            "codec": self.codec,
            "alpha": self.alpha,
            "tags": list(self.tags),
            "credits": [dict(c) for c in self.credits],
            "licence": self.licence,
            "licence_notes": self.licence_notes,
            "commercial": self.commercial,
            "origin": self.origin,
            "private": self.private,
            "source_live_id": self.source_live_id,
            "slug_hint": self.slug_hint,
            "bake_version": self.bake_version,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "BakeRecipe":
        if not isinstance(raw, dict):
            raise ValueError("recipe must be a JSON object")
        sz = _validate_size(raw.get("size", (854, 480)))
        raw_params = raw.get("params")
        if raw_params is None:
            params: Dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = dict(raw_params)
        else:
            raise ValueError("params must be a dict")
        kind = raw.get("kind")
        if kind in ("model", "fly") and "model" in params:
            params["model"] = _clean_model_name(params["model"])
        fps = raw.get("fps", 30)
        if isinstance(fps, bool) or not isinstance(fps, int):
            raise ValueError(f"fps must be a whole number from 1 to 240, got {fps!r}")
        bpm = _num(raw.get("bpm", 120.0), "bpm", 20.0, 400.0)
        alpha = raw.get("alpha", False)
        if not isinstance(alpha, bool):
            raise ValueError("alpha must be true or false")
        private = raw.get("private", False)
        if not isinstance(private, bool):
            raise ValueError("private must be true or false")
        commercial = raw.get("commercial")
        if commercial is not None and not isinstance(commercial, bool):
            raise ValueError("commercial must be true, false, or null")
        bake_version = raw.get("bake_version", BAKE_VERSION)
        if isinstance(bake_version, bool) or not isinstance(bake_version, int) or bake_version < 1:
            raise ValueError(f"bake_version must be a positive whole number, got {bake_version!r}")
        codec = raw.get("codec", "auto")
        if not isinstance(codec, str):
            raise ValueError(f"unknown codec {codec!r}")
        raw_tags = raw.get("tags")
        if raw_tags is None:
            tags_list = ["baked"]
        elif isinstance(raw_tags, (list, tuple)):
            tags_list = list(raw_tags)
        else:
            raise ValueError("tags must be a list of strings")
        return cls(
            kind=kind,
            title=_clean_str(raw.get("title", ""), 120),
            params=params,
            size=sz,
            fps=fps,
            beats=raw.get("beats", 8),
            bpm=bpm,
            codec=codec,
            alpha=alpha,
            tags=tuple(_lk_sc.clean_tags(tags_list)),
            credits=tuple(normalize_credits(raw.get("credits"))),
            licence=_clean_str(raw.get("licence", ""), 120),
            licence_notes=_clean_str(raw.get("licence_notes", ""), 400),
            commercial=commercial,
            origin=raw.get("origin"),
            private=private,
            source_live_id=raw.get("source_live_id"),
            slug_hint=raw.get("slug_hint"),
            bake_version=bake_version,
        )


def _merge_tags(base: Sequence[str], extra: Optional[Sequence[str]], origin: Optional[str], private: bool) -> Tuple[str, ...]:
    merged: List[str] = list(base) + (list(extra) if extra else [])
    if "baked" not in merged:
        merged.insert(0, "baked")
    if private and "private" not in merged:
        merged.append("private")
    if origin is not None:
        merged = _lk_sc.with_origin_tag(merged, origin)
    return tuple(_lk_sc.clean_tags(merged))


# ------------------------------------------------------------------ recipe factories

def model_recipe(
    model: str,
    *,
    skin: Optional[str] = None,
    camera_move: str = "orbit",
    look: Optional[dict] = None,
    title: Optional[str] = None,
    preset: str = "venue11",
    size=None,
    fps=None,
    beats=None,
    bpm=None,
    codec=None,
    alpha: bool = False,
    tags: Optional[Sequence[str]] = None,
    credits: Any = None,
    licence: str = "",
    licence_notes: str = "",
    commercial: Optional[bool] = None,
    origin: Optional[str] = None,
    private: bool = False,
    slug_hint: Optional[str] = None,
) -> BakeRecipe:
    """Create a recipe that bakes a 3D `.glb` model with an optional skin and looping camera move."""
    name = _clean_model_name(model)
    if camera_move not in CAMERA_MOVES:
        raise ValueError(f"unknown camera_move {camera_move!r}, expected one of {CAMERA_MOVES}")
    sz, f, b, tempo, c = _preset_defaults(preset, size, fps, beats, bpm, codec)
    clean_look = _clean_look(look)
    skin_id = skin.strip() if isinstance(skin, str) and skin.strip() else None
    params = {"model": name, "skin": skin_id, "camera_move": camera_move, "look": clean_look}
    return BakeRecipe(
        kind="model",
        title=_clean_str(title, 120) or name,
        params=params,
        size=sz,
        fps=f,
        beats=b,
        bpm=tempo,
        codec=c,
        alpha=bool(alpha),
        tags=_merge_tags(["baked", "model", camera_move.replace("_", "-")], tags, origin, private),
        credits=tuple(normalize_credits(credits)),
        licence=_clean_str(licence, 120),
        licence_notes=_clean_str(licence_notes, 400),
        commercial=commercial,
        origin=origin,
        private=bool(private),
        source_live_id=_meshes.PREFIX + name,
        slug_hint=slug_hint,
    )


def fly_recipe(
    model: str,
    *,
    axis: int = 0,
    fly_move: str = "cruise",
    cycles: int = 1,
    skin: Optional[str] = None,
    look: Optional[dict] = None,
    title: Optional[str] = None,
    preset: str = "venue11",
    size=None,
    fps=None,
    beats=None,
    bpm=None,
    codec=None,
    alpha: bool = False,
    tags: Optional[Sequence[str]] = None,
    credits: Any = None,
    licence: str = "",
    licence_notes: str = "",
    commercial: Optional[bool] = None,
    origin: Optional[str] = None,
    private: bool = False,
    slug_hint: Optional[str] = None,
) -> BakeRecipe:
    """Create a recipe that bakes a 3D fly-through world (`fly=1`) into a seamless loop."""
    name = _clean_model_name(model)
    if isinstance(axis, bool) or not isinstance(axis, int) or axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0 (Z), 1 (X), or 2 (Y), got {axis!r}")
    if fly_move not in FLY_MOVES:
        raise ValueError(f"unknown fly_move {fly_move!r}, expected one of {FLY_MOVES}")
    if isinstance(cycles, bool) or not isinstance(cycles, int) or not (1 <= abs(cycles) <= 8):
        raise ValueError(f"cycles must be a non-zero whole number between -8 and 8, got {cycles!r}")
    sz, f, b, tempo, c = _preset_defaults(preset, size, fps, beats, bpm, codec)
    clean_look = _clean_look(look)
    skin_id = skin.strip() if isinstance(skin, str) and skin.strip() else None
    params = {
        "model": name,
        "axis": axis,
        "fly_move": fly_move,
        "cycles": cycles,
        "skin": skin_id,
        "look": clean_look,
    }
    return BakeRecipe(
        kind="fly",
        title=_clean_str(title, 120) or name,
        params=params,
        size=sz,
        fps=f,
        beats=b,
        bpm=tempo,
        codec=c,
        alpha=bool(alpha),
        tags=_merge_tags(["baked", "fly", "model", fly_move.replace("_", "-")], tags, origin, private),
        credits=tuple(normalize_credits(credits)),
        licence=_clean_str(licence, 120),
        licence_notes=_clean_str(licence_notes, 400),
        commercial=commercial,
        origin=origin,
        private=bool(private),
        source_live_id=_meshes.PREFIX + name,
        slug_hint=slug_hint,
    )


def morph_recipe(
    source_a: str,
    source_b: str,
    *,
    mode: str = "roundtrip",
    title: Optional[str] = None,
    preset: str = "venue11",
    size=None,
    fps=None,
    beats=None,
    bpm=None,
    codec=None,
    alpha: bool = False,
    tags: Optional[Sequence[str]] = None,
    credits: Any = None,
    licence: str = "",
    licence_notes: str = "",
    commercial: Optional[bool] = None,
    origin: Optional[str] = None,
    private: bool = False,
    slug_hint: Optional[str] = None,
) -> BakeRecipe:
    """Create a recipe that bakes an A-to-B morph pair using Stage's `morph` transition reveal."""
    if not isinstance(source_a, str) or not source_a.strip():
        raise ValueError("source_a is required")
    if not isinstance(source_b, str) or not source_b.strip():
        raise ValueError("source_b is required")
    if mode not in MORPH_MODES:
        raise ValueError(f"unknown mode {mode!r}, expected one of {MORPH_MODES}")
    sz, f, b, tempo, c = _preset_defaults(preset, size, fps, beats, bpm, codec)
    a, b_src = source_a.strip(), source_b.strip()
    def _short(s):
        return s.split(":", 1)[1] if ":" in s else s
    default_title = f"{_short(a)} to {_short(b_src)}"
    params = {"source_a": a, "source_b": b_src, "mode": mode}
    return BakeRecipe(
        kind="morph",
        title=_clean_str(title, 120) or default_title,
        params=params,
        size=sz,
        fps=f,
        beats=b,
        bpm=tempo,
        codec=c,
        alpha=bool(alpha),
        tags=_merge_tags(["baked", "morph"], tags, origin, private),
        credits=tuple(normalize_credits(credits)),
        licence=_clean_str(licence, 120),
        licence_notes=_clean_str(licence_notes, 400),
        commercial=commercial,
        origin=origin,
        private=bool(private),
        source_live_id=f"morph:{a}->{b_src}",
        slug_hint=slug_hint,
    )


def _normalize_chapter_scenes(scenes: Sequence[dict]) -> List[dict]:
    if not isinstance(scenes, (list, tuple)) or not scenes:
        raise ValueError("a chapter needs at least one scene")
    out: List[dict] = []
    for i, sc in enumerate(scenes):
        if not isinstance(sc, dict):
            raise ValueError(f"scene {i} must be a dict")
        beats = _num(sc.get("beats", 4), f"scene[{i}].beats", 0.25, 2048.0)
        trans = str(sc.get("transition", "fade"))
        if trans not in CHAPTER_TRANSITIONS:
            raise ValueError(f"unknown transition {trans!r} in scene {i}")
        trans_beats = _num(sc.get("transition_beats", min(1.0, beats * 0.25)), f"scene[{i}].transition_beats", 0.0, beats)
        layers_out: List[dict] = []
        if "layers" in sc and isinstance(sc["layers"], list):
            for lyr in sc["layers"]:
                if isinstance(lyr, dict) and isinstance(lyr.get("clip_id"), str) and lyr["clip_id"].strip():
                    layers_out.append({
                        "clip_id": lyr["clip_id"].strip(),
                        "blend": str(lyr.get("blend", "add")),
                        "opacity": _num(lyr.get("opacity", 1.0), "opacity", 0.0, 1.0),
                        "skin": lyr.get("skin") if isinstance(lyr.get("skin"), str) and lyr.get("skin").strip() else None,
                        "gen": dict(lyr.get("gen") or {}),
                    })
        elif "clips" in sc and isinstance(sc["clips"], list):
            for idx, cid in enumerate(sc["clips"]):
                if isinstance(cid, str) and cid.strip():
                    layers_out.append({
                        "clip_id": cid.strip(),
                        "blend": "alpha" if idx > 0 or cid.startswith(_meshes.PREFIX) else "add",
                        "opacity": 1.0,
                        "skin": None,
                        "gen": {},
                    })
        if not layers_out:
            raise ValueError(f"scene {i} has no clips or layers")
        out.append({
            "beats": beats,
            "transition": trans,
            "transition_beats": trans_beats,
            "layers": layers_out,
        })
    return out


def chapter_recipe(
    title: str,
    scenes: Sequence[dict],
    *,
    theme: Optional[str] = None,
    show_name: Optional[str] = None,
    preset: str = "venue11",
    size=None,
    fps=None,
    beats=None,
    bpm=None,
    codec=None,
    alpha: bool = False,
    tags: Optional[Sequence[str]] = None,
    credits: Any = None,
    licence: str = "",
    licence_notes: str = "",
    commercial: Optional[bool] = None,
    origin: Optional[str] = None,
    private: bool = False,
    slug_hint: Optional[str] = None,
) -> BakeRecipe:
    """Create a recipe that bakes a themed-show chapter into a looping clip."""
    norm_scenes = _normalize_chapter_scenes(scenes)
    total_beats = sum(s["beats"] for s in norm_scenes) if beats is None else beats
    sz, f, b, tempo, c = _preset_defaults(preset, size, fps, total_beats, bpm, codec)
    theme_clean = _clean_str(theme, 48) if theme else None
    show_clean = _clean_str(show_name, 48) if show_name else None
    base_tags = ["baked", "chapter"]
    if theme_clean:
        base_tags.append(_lk_lib.slugify(theme_clean)[:24])
    if show_clean:
        base_tags.append(_lk_lib.slugify(show_clean)[:24])
    params = {"theme": theme_clean, "show_name": show_clean, "scenes": norm_scenes}
    live_id = f"chapter:{theme_clean or show_clean or 'show'}:{_lk_lib.slugify(title)}"
    return BakeRecipe(
        kind="chapter",
        title=_clean_str(title, 120),
        params=params,
        size=sz,
        fps=f,
        beats=b,
        bpm=tempo,
        codec=c,
        alpha=bool(alpha),
        tags=_merge_tags(base_tags, tags, origin, private),
        credits=tuple(normalize_credits(credits)),
        licence=_clean_str(licence, 120),
        licence_notes=_clean_str(licence_notes, 400),
        commercial=commercial,
        origin=origin,
        private=bool(private),
        source_live_id=live_id,
        slug_hint=slug_hint,
    )


def _merge_chapter_kwargs(defaults: dict, overrides: dict) -> dict:
    """Merge show/chapter defaults with explicit caller/CLI overrides without duplicate keywords."""
    merged = dict(defaults)
    for k, v in overrides.items():
        if k == "tags":
            base_tags = list(merged.get("tags") or ())
            extra_tags = list(v or ())
            merged["tags"] = base_tags + [t for t in extra_tags if t not in base_tags]
        elif k in ("credits", "licence", "licence_notes"):
            if v:
                merged[k] = v
        elif k == "private":
            merged["private"] = bool(merged.get("private", False) or v)
        elif v is not None:
            merged[k] = v
    return merged


def chapters_from_show(
    show_data: dict,
    *,
    chapter_name: Optional[str] = None,
    theme: Optional[str] = None,
    show_name: Optional[str] = None,
    preset: str = "venue11",
    **kwargs,
) -> List[BakeRecipe]:
    """Extract chapter BakeRecipes from either a themed-show JSON (`chapters: [...]`) or a Stage show JSON."""
    if not isinstance(show_data, dict):
        raise ValueError("show data must be a JSON object")
    doc_private = bool(show_data.get("private", False))
    doc_licence = show_data.get("licence", show_data.get("license", ""))
    doc_credits = show_data.get("credits")
    doc_theme = theme or show_data.get("theme")

    recipes: List[BakeRecipe] = []
    if isinstance(show_data.get("chapters"), list):
        for ch in show_data["chapters"]:
            if not isinstance(ch, dict):
                continue
            name = _clean_str(ch.get("name") or ch.get("title") or "Chapter", 120)
            if chapter_name and name.lower() != chapter_name.strip().lower():
                continue
            ch_defaults = {
                "theme": doc_theme,
                "show_name": show_name or show_data.get("name"),
                "preset": preset,
                "beats": ch.get("beats"),
                "tags": ch.get("tags"),
                "credits": ch.get("credits") or doc_credits,
                "licence": ch.get("licence", ch.get("license", doc_licence)),
                "licence_notes": ch.get("licence_notes", ""),
                "commercial": ch.get("commercial", show_data.get("commercial")),
                "origin": ch.get("origin", show_data.get("origin")),
                "private": bool(ch.get("private", doc_private)),
            }
            rec = chapter_recipe(name, ch.get("scenes") or [], **_merge_chapter_kwargs(ch_defaults, kwargs))
            recipes.append(rec)
        return recipes

    # Stage show JSON (`format == "stage-comp"` or `decks` list): each deck becomes a chapter, each filled column a scene
    decks = show_data.get("decks")
    if isinstance(decks, list):
        layers_meta = show_data.get("layers") or []
        for d_idx, deck in enumerate(decks):
            if not isinstance(deck, dict):
                continue
            d_name = _clean_str(deck.get("name") or f"Deck {d_idx + 1}", 120)
            if chapter_name and d_name.lower() != chapter_name.strip().lower():
                continue
            slots = deck.get("slots") or {}
            cols: Dict[int, List[Tuple[int, dict]]] = {}
            for key, slot in slots.items():
                if not isinstance(key, str) or ":" not in key or not isinstance(slot, dict):
                    continue
                clip = slot.get("clip")
                if not isinstance(clip, dict) or not isinstance(clip.get("id"), str):
                    continue
                try:
                    li, ci = (int(x) for x in key.split(":", 1))
                except ValueError:
                    continue
                cols.setdefault(ci, []).append((li, slot))
            scenes: List[dict] = []
            for ci in sorted(cols):
                scene_layers = []
                col_beats = 4.0
                for li, slot in sorted(cols[ci]):
                    lm = layers_meta[li] if 0 <= li < len(layers_meta) else {}
                    clip = slot["clip"]
                    col_beats = max(col_beats, float(clip.get("beats") or 4.0))
                    op = 1.0
                    try:
                        op = float(lm.get("bank", {}).get("opacity", {}).get("base", 1.0))
                    except (TypeError, ValueError, AttributeError):
                        op = 1.0
                    skin_d = slot.get("skin")
                    skin_id = skin_d.get("id") if isinstance(skin_d, dict) else None
                    gen_vals = {}
                    if isinstance(slot.get("gen"), dict):
                        for gk, gv in slot["gen"].items():
                            if isinstance(gv, dict) and isinstance(gv.get("base"), (int, float)):
                                gen_vals[gk] = float(gv["base"])
                    scene_layers.append({
                        "clip_id": clip["id"],
                        "blend": str(lm.get("blend", "add")),
                        "opacity": min(max(op, 0.0), 1.0),
                        "skin": skin_id,
                        "gen": gen_vals,
                    })
                if scene_layers:
                    scenes.append({"beats": col_beats, "transition": "fade", "layers": scene_layers})
            if scenes:
                deck_defaults = {
                    "theme": doc_theme,
                    "show_name": show_name or show_data.get("show"),
                    "preset": preset,
                    "credits": doc_credits,
                    "licence": doc_licence,
                    "private": doc_private,
                }
                recipes.append(chapter_recipe(d_name, scenes, **_merge_chapter_kwargs(deck_defaults, kwargs)))
    return recipes


# ------------------------------------------------------------------ variant expansion

def expand_model_variants(
    model: str,
    *,
    camera_moves: Sequence[str] = ("orbit", "hero_tilt", "low_sweep"),
    skins: Sequence[Optional[str]] = (None,),
    **kwargs,
) -> List[BakeRecipe]:
    """Expand a 3D model across camera moves and skins into a deterministic list of BakeRecipes."""
    if not camera_moves:
        raise ValueError("at least one camera_move is required")
    if not skins:
        skins = (None,)
    out: List[BakeRecipe] = []
    for move in camera_moves:
        for skin in skins:
            out.append(model_recipe(model, skin=skin, camera_move=move, **kwargs))
    return out


def expand_fly_variants(
    model: str,
    *,
    axis: int = 0,
    fly_moves: Sequence[str] = ("cruise", "banked"),
    skins: Sequence[Optional[str]] = (None,),
    **kwargs,
) -> List[BakeRecipe]:
    """Expand a fly-through world across flight moves and skins."""
    if not fly_moves:
        raise ValueError("at least one fly_move is required")
    if not skins:
        skins = (None,)
    out: List[BakeRecipe] = []
    for move in fly_moves:
        for skin in skins:
            out.append(fly_recipe(model, axis=axis, fly_move=move, skin=skin, **kwargs))
    return out


def expand_morph_pairs(
    pairs: Sequence[Tuple[str, str]],
    *,
    mode: str = "roundtrip",
    **kwargs,
) -> List[BakeRecipe]:
    """Expand chosen `(source_a, source_b)` pairs into morph BakeRecipes."""
    if not pairs:
        raise ValueError("at least one morph pair is required")
    return [morph_recipe(a, b, mode=mode, **kwargs) for a, b in pairs]


# ------------------------------------------------------------------ Stage compositor plan builder

def _skin_draw(skin_id: Optional[str], u: float, clip_meta: Optional[dict]) -> Optional[dict]:
    if not skin_id:
        return None
    meta = (clip_meta or {}).get(skin_id) or {}
    frames = max(1, int(meta.get("frames", 60)))
    return {"clip_id": skin_id, "frame": (u % 1.0) * frames}


def _model_gen_values(recipe: BakeRecipe, u: float) -> Dict[str, float]:
    """Evaluate periodic model controls at loop phase `u` in [0, 1]."""
    g = dict(_MODEL_DEFAULTS)
    g.update(recipe.params.get("look") or {})
    move = recipe.params.get("camera_move", "orbit")
    # 1 full rotation over `recipe.beats`: speed is turns per 4 beats -> 4.0 / beats
    one_turn_speed = 4.0 / float(recipe.beats)
    ang = 2.0 * math.pi * u
    if move == "orbit":
        g["speed"] = one_turn_speed
        g.setdefault("tilt", 0.15)
    elif move == "hero_tilt":
        g["speed"] = one_turn_speed
        g["tilt"] = 0.15 + 0.25 * math.sin(ang)
        g["size"] = 0.85 + 0.12 * (0.5 - 0.5 * math.cos(ang))
    elif move == "low_sweep":
        g["speed"] = one_turn_speed
        g["tilt"] = -0.35 + 0.12 * math.sin(ang)
        g["size"] = 1.05
    elif move == "wobble_spin":
        g["speed"] = one_turn_speed
        g["wobble"] = 0.45
        g["tilt"] = 0.12 * math.sin(ang)
    elif move == "top_down":
        g["speed"] = one_turn_speed
        g["tilt"] = 0.65
        g["size"] = 0.90
    if recipe.params.get("skin"):
        g["skin"] = float(recipe.params.get("look", {}).get("skin", 1.0))
    return g


def _fly_gen_values(recipe: BakeRecipe, u: float) -> Dict[str, float]:
    """Evaluate periodic fly-through controls at loop phase `u` in [0, 1]."""
    g = dict(_MODEL_DEFAULTS)
    g.update(recipe.params.get("look") or {})
    g["fly"] = 1.0
    g["axis"] = float(recipe.params.get("axis", 0))
    cycles = int(recipe.params.get("cycles", 1))
    # fly_speed is segment lengths per 4 beats -> exact integer lengths over `recipe.beats`
    g["fly_speed"] = float(cycles) * 4.0 / float(recipe.beats)
    move = recipe.params.get("fly_move", "cruise")
    ang = 2.0 * math.pi * u
    if move == "cruise":
        g["lane_x"] = 0.0
        g["lane_y"] = 0.0
        g["look_x"] = 0.0
        g["look_y"] = 0.0
        g["roll"] = 0.0
    elif move == "banked":
        g["lane_x"] = 0.35 * math.sin(ang)
        g["lane_y"] = 0.15 * math.sin(2.0 * ang)
        g["look_x"] = 0.18 * math.cos(ang)
        g["roll"] = -0.22 * math.sin(ang)
    elif move == "weave":
        g["lane_x"] = 0.5 * math.sin(ang)
        g["lane_y"] = 0.35 * math.cos(ang)
        g["look_x"] = 0.25 * math.cos(ang)
        g["look_y"] = -0.15 * math.sin(ang)
        g["roll"] = -0.15 * math.sin(ang)
    elif move == "barrel_roll":
        # roll wraps seamlessly from -1 to +1 (-180 deg to +180 deg = one full turn)
        g["roll"] = -1.0 + 2.0 * (u % 1.0)
        g["lane_x"] = 0.0
        g["lane_y"] = 0.0
    return g


def _clip_draw_entry(clip_id: str, u: float, clip_meta: Optional[dict], *, opacity: float = 1.0,
                     reveal: Optional[dict] = None, gen: Optional[dict] = None, skin: Optional[dict] = None) -> dict:
    meta = (clip_meta or {}).get(clip_id) or {}
    frames = max(1, int(meta.get("frames", 60))) if not clip_id.startswith(("model:", "gen:")) else 1
    pos = u % 1.0
    d = {
        "clip_id": clip_id,
        "name": clip_id,
        "position": pos,
        "frame": pos * frames,
        "frames": frames,
        "opacity": float(opacity),
        "reveal": reveal,
        "values": dict(_DEFAULT_DRAW_VALUES),
        "effects": [],
    }
    if gen is not None:
        d["gen"] = gen
    if skin is not None:
        d["skin"] = skin
    return d


def build_plan_at(recipe: BakeRecipe, frame_index: int, total_frames: int, *, clip_meta: Optional[dict] = None) -> dict:
    """Build the exact Stage `Compositor` plan dict for frame `frame_index` of `total_frames`."""
    u = float(frame_index) / float(max(total_frames, 1))
    beat = u * float(recipe.beats)
    dt = 1.0 / float(recipe.fps)
    layers: List[dict] = []

    if recipe.kind == "model":
        cid = _meshes.PREFIX + recipe.params["model"]
        gen = _model_gen_values(recipe, u)
        skin = _skin_draw(recipe.params.get("skin"), u, clip_meta)
        layers.append({
            "layer": 0,
            "uid": "bake-0",
            "blend": "alpha",
            "opacity": 1.0,
            "effects": [],
            "selection": {"kind": "all", "values": {}},
            "draws": [_clip_draw_entry(cid, u, clip_meta, gen=gen, skin=skin)],
        })
    elif recipe.kind == "fly":
        cid = _meshes.PREFIX + recipe.params["model"]
        gen = _fly_gen_values(recipe, u)
        skin = _skin_draw(recipe.params.get("skin"), u, clip_meta)
        layers.append({
            "layer": 0,
            "uid": "bake-0",
            "blend": "alpha",
            "opacity": 1.0,
            "effects": [],
            "selection": {"kind": "all", "values": {}},
            "draws": [_clip_draw_entry(cid, u, clip_meta, gen=gen, skin=skin)],
        })
    elif recipe.kind == "morph":
        mode = recipe.params.get("mode", "roundtrip")
        if mode == "roundtrip":
            # Smooth cosine ping-pong: 0 at u=0, 1 at u=0.5, 0 at u=1
            progress = 0.5 - 0.5 * math.cos(2.0 * math.pi * u)
        else:
            progress = min(max(u, 0.0), 1.0)
        src_a = recipe.params["source_a"]
        src_b = recipe.params["source_b"]
        gen_a = dict(_MODEL_DEFAULTS) if src_a.startswith(_meshes.PREFIX) else None
        gen_b = dict(_MODEL_DEFAULTS) if src_b.startswith(_meshes.PREFIX) else None
        draws = [
            _clip_draw_entry(src_a, u, clip_meta, opacity=1.0 - progress, gen=gen_a),
            _clip_draw_entry(
                src_b,
                u,
                clip_meta,
                opacity=1.0,
                reveal={"kind": "morph", "progress": progress, "fade": 1.0},
                gen=gen_b,
            ),
        ]
        layers.append({
            "layer": 0,
            "uid": "bake-0",
            "blend": "alpha",
            "opacity": 1.0,
            "effects": [],
            "selection": {"kind": "all", "values": {}},
            "draws": draws,
        })
    elif recipe.kind == "chapter":
        scenes = recipe.params["scenes"]
        total_scene_beats = sum(s["beats"] for s in scenes)
        local_beat = (u % 1.0) * total_scene_beats
        acc = 0.0
        cur_idx = 0
        in_scene = 0.0
        for idx, sc in enumerate(scenes):
            if local_beat < acc + sc["beats"] or idx == len(scenes) - 1:
                cur_idx = idx
                in_scene = max(0.0, local_beat - acc)
                break
            acc += sc["beats"]
        cur = scenes[cur_idx]
        prev = scenes[(cur_idx - 1) % len(scenes)] if len(scenes) > 1 else None
        tb = float(cur.get("transition_beats", 0.0))
        trans = cur.get("transition", "fade")
        in_trans = prev is not None and tb > 1e-6 and in_scene < tb and trans != "cut"
        t_prog = (in_scene / tb) if in_trans else 1.0

        max_layers = max(len(cur["layers"]), len(prev["layers"]) if in_trans else 0)
        for li in range(max_layers):
            cur_l = cur["layers"][li] if li < len(cur["layers"]) else None
            prev_l = prev["layers"][li] if (in_trans and li < len(prev["layers"])) else None
            draws = []
            if prev_l is not None:
                p_gen = dict(_MODEL_DEFAULTS, **prev_l.get("gen", {})) if prev_l["clip_id"].startswith(_meshes.PREFIX) else None
                draws.append(
                    _clip_draw_entry(
                        prev_l["clip_id"],
                        u,
                        clip_meta,
                        opacity=(1.0 - t_prog) * prev_l["opacity"],
                        gen=p_gen,
                        skin=_skin_draw(prev_l.get("skin"), u, clip_meta),
                    )
                )
            if cur_l is not None:
                c_gen = dict(_MODEL_DEFAULTS, **cur_l.get("gen", {})) if cur_l["clip_id"].startswith(_meshes.PREFIX) else None
                reveal = {"kind": trans, "progress": t_prog, "fade": t_prog} if (in_trans and trans != "fade") else None
                op = (t_prog if in_trans else 1.0) * cur_l["opacity"]
                draws.append(
                    _clip_draw_entry(
                        cur_l["clip_id"],
                        u,
                        clip_meta,
                        opacity=op,
                        reveal=reveal,
                        gen=c_gen,
                        skin=_skin_draw(cur_l.get("skin"), u, clip_meta),
                    )
                )
            if draws:
                ref = cur_l or prev_l
                layers.append({
                    "layer": li,
                    "uid": f"bake-{li}",
                    "blend": ref.get("blend", "add"),
                    "opacity": 1.0,
                    "effects": [],
                    "selection": {"kind": "all", "values": {}},
                    "draws": draws,
                })

    return {
        "beat": beat,
        "bpm": float(recipe.bpm),
        "dt": dt,
        "master": 1.0,
        "layers": layers,
        "preview": [],
    }


def build_plans(recipe: BakeRecipe, *, clip_meta: Optional[dict] = None) -> List[dict]:
    """Build the complete ordered list of Stage compositor plans for `recipe`."""
    n = recipe.frames()
    return [build_plan_at(recipe, i, n, clip_meta=clip_meta) for i in range(n)]
