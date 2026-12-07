"""Look descriptions: one JSON file plus one GLSL file per look in studio/looks/.

Why JSON + GLSL and not Python modules: a look is data (a shader and a parameter table), not behaviour. JSON can be
listed, validated and edited by a future UI without running any code, a look can be added by dropping two files in
a folder, and the GLSL stays a plain shader file with editor highlighting. Everything that is code lives once in
the renderer and the shared GLSL library.

The JSON fields:

    name            lowercase letters, digits and underscores (also the file stem)
    title           display name
    family          mandala | tunnel | flyover | lines | organic | particles | feedback
    description     one or two sentences
    shader          GLSL file name in the same folder; it defines  vec3 look(vec2 p, vec2 uv)
    params          {name: {kind, min, max, default, doc}}; kind is
                        float  any value in range
                        whole  a whole number (counts, symmetry orders)
                        rate   cycles per bar (4 beats); uploaded as WHOLE cycles per loop (see phase.loop_cycles)
    variation_axes  parameter names that batch export varies by seed
    palette         default palette name (any palette works with any look)
    beats           suggested loop lengths, from 4, 8, 16
    tags            lowercase sidecar tags
    transparent     true when the look draws on true black and can be exported with alpha (alpha from brightness)
    feedback        true when the shader reads its previous frame (prev(uv)); export runs warm-up passes
    supersample     1, 2 or 3: render this many times larger per axis and box-filter down (export only)
    codec           hap (default) or hap_q (smooth gradients that DXT1 would band)

Every look gets a `pal_rate` parameter (palette cycles per bar) if it does not declare one. Uniform names in the
shader are the parameter names with a `p_` prefix.
"""
import json
import math
import re
from pathlib import Path
from typing import Dict, NamedTuple, Optional, Tuple

from . import palettes
from . import phase as _ph

LOOKS_DIR = Path(__file__).resolve().parent / "looks"
KINDS = ("float", "whole", "rate")
FAMILIES = ("mandala", "tunnel", "flyover", "lines", "organic", "particles", "feedback")
CODECS = ("hap", "hap_q")
_NAME = re.compile(r"[a-z][a-z0-9_]{0,39}")
_FILE = re.compile(r"[A-Za-z0-9_.-]+\.glsl")
_LOOK_FN = re.compile(r"\bvec3\s+look\s*\(")
PAL_RATE = {"kind": "rate", "min": -2.0, "max": 2.0, "default": 0.25,
            "doc": "palette cycles per bar (whole cycles per loop)"}


class Param(NamedTuple):
    name: str
    kind: str
    lo: float
    hi: float
    default: float
    doc: str

    def clamp(self, v) -> float:
        f = float(v)
        if not math.isfinite(f):
            raise ValueError(f"{self.name}: value must be finite, got {v!r}")
        f = min(max(f, self.lo), self.hi)
        if self.kind == "whole":
            f = float(math.floor(f + 0.5))
        return f


class Look(NamedTuple):
    name: str
    title: str
    family: str
    description: str
    shader: Optional[str]
    source: str
    params: Dict[str, Param]
    variation_axes: Tuple[str, ...]
    palette: str
    beats: Tuple[int, ...]
    tags: Tuple[str, ...]
    transparent: bool
    feedback: bool
    supersample: int
    codec: str

    def values(self, overrides: Optional[dict] = None) -> Dict[str, float]:
        """Authored values: defaults with `overrides` applied, clamped to range (whole numbers rounded)."""
        out = {n: p.default for n, p in self.params.items()}
        for k, v in (overrides or {}).items():
            if k not in self.params:
                raise KeyError(f"look {self.name} has no parameter {k!r}")
            out[k] = self.params[k].clamp(v)
        return out

    def variation(self, seed: int, overrides: Optional[dict] = None) -> Dict[str, float]:
        """Values for one batch variation: each variation axis takes a value in its range that depends only on the
        seed and the parameter name; everything else keeps its default; `overrides` win over both."""
        out = {n: p.default for n, p in self.params.items()}
        for n in self.variation_axes:
            p = self.params[n]
            u = _ph.seed_unit(seed, f"{self.name}:{n}")
            if p.kind == "whole":
                out[n] = float(math.floor(p.lo + u * (p.hi - p.lo + 1)))
                out[n] = min(out[n], p.hi)
            else:
                out[n] = p.clamp(p.lo + u * (p.hi - p.lo))
        for k, v in (overrides or {}).items():
            if k not in self.params:
                raise KeyError(f"look {self.name} has no parameter {k!r}")
            out[k] = self.params[k].clamp(v)
        return out

    def uniforms(self, values: Dict[str, float], beats) -> Dict[str, float]:
        """Shader uniforms p_<name>: rates turned into whole cycles per loop for a loop of `beats` beats."""
        u = {}
        for n, p in self.params.items():
            v = values.get(n, p.default)
            u["p_" + n] = float(_ph.loop_cycles(v, beats)) if p.kind == "rate" else float(p.clamp(v))
        return u

    def metadata(self) -> dict:
        """Plain JSON a user interface needs to show and edit this look."""
        return {"name": self.name, "title": self.title, "family": self.family, "description": self.description,
                "palette": self.palette, "beats": list(self.beats), "tags": list(self.tags),
                "transparent": self.transparent, "feedback": self.feedback, "supersample": self.supersample,
                "codec": self.codec, "variation_axes": list(self.variation_axes),
                "params": [{"name": p.name, "kind": p.kind, "min": p.lo, "max": p.hi, "default": p.default,
                            "doc": p.doc} for p in self.params.values()]}


def _num(v, what) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{what}: must be a finite number, got {v!r}")
    return float(v)


def from_dict(d: dict, folder: Optional[Path] = None) -> Look:
    """Validate a look description. `source` may be given inline instead of `shader` (tests, future editors)."""
    if not isinstance(d, dict):
        raise ValueError("a look description must be a JSON object")
    name = d.get("name")
    if not (isinstance(name, str) and _NAME.fullmatch(name)):
        raise ValueError(f"name: lowercase letters, digits and underscores, got {name!r}")
    fam = d.get("family")
    if fam not in FAMILIES:
        raise ValueError(f"{name}: family must be one of {FAMILIES}, got {fam!r}")
    for k in ("title", "description"):
        if not (isinstance(d.get(k), str) and d[k].strip()):
            raise ValueError(f"{name}: {k} is required")
    src, shader = d.get("source"), d.get("shader")
    if src is None:
        if not (isinstance(shader, str) and _FILE.fullmatch(shader)) or folder is None:
            raise ValueError(f"{name}: shader must be a bare .glsl file name, got {shader!r}")
        path = folder / shader
        if not path.is_file():
            raise ValueError(f"{name}: shader file {shader} not found")
        src = path.read_text(encoding="utf-8")
    if not (isinstance(src, str) and _LOOK_FN.search(src)):
        raise ValueError(f"{name}: the shader must define vec3 look(vec2 p, vec2 uv)")
    raw = d.get("params")
    if not isinstance(raw, dict):
        raise ValueError(f"{name}: params must be an object")
    raw = dict(raw)
    raw.setdefault("pal_rate", PAL_RATE)
    params = {}
    for pn, pd in raw.items():
        if not (isinstance(pn, str) and _NAME.fullmatch(pn)):
            raise ValueError(f"{name}: bad parameter name {pn!r}")
        if not isinstance(pd, dict):
            raise ValueError(f"{name}.{pn}: must be an object")
        kind = pd.get("kind", "float")
        if kind not in KINDS:
            raise ValueError(f"{name}.{pn}: kind must be one of {KINDS}, got {kind!r}")
        lo, hi, df = (_num(pd.get(k), f"{name}.{pn}.{k}") for k in ("min", "max", "default"))
        if not lo <= df <= hi:
            raise ValueError(f"{name}.{pn}: need min <= default <= max, got {lo}, {df}, {hi}")
        if kind == "whole" and not (df.is_integer() and lo.is_integer() and hi.is_integer()):
            raise ValueError(f"{name}.{pn}: a whole parameter needs whole min, max and default")
        params[pn] = Param(pn, kind, lo, hi, df, str(pd.get("doc", "")))
    axes = d.get("variation_axes")
    if not (isinstance(axes, list) and axes and all(a in params for a in axes)):
        raise ValueError(f"{name}: variation_axes must name parameters, got {axes!r}")
    pal = d.get("palette")
    if pal not in palettes.PALETTES:
        raise ValueError(f"{name}: unknown palette {pal!r}")
    beats = d.get("beats")
    if not (isinstance(beats, list) and beats and all(b in (4, 8, 16) for b in beats)):
        raise ValueError(f"{name}: beats must be a list from 4, 8, 16, got {beats!r}")
    tags = d.get("tags")
    if not (isinstance(tags, list) and tags and all(isinstance(t, str) and re.fullmatch(r"[a-z0-9-]{1,24}", t)
                                                    for t in tags)):
        raise ValueError(f"{name}: tags must be short lowercase words, got {tags!r}")
    ss = d.get("supersample", 1)
    if ss not in (1, 2, 3):
        raise ValueError(f"{name}: supersample must be 1, 2 or 3, got {ss!r}")
    codec = d.get("codec", "hap")
    if codec not in CODECS:
        raise ValueError(f"{name}: codec must be one of {CODECS}, got {codec!r}")
    return Look(name, d["title"].strip(), fam, d["description"].strip(), shader, src, params, tuple(axes), pal,
                tuple(beats), tuple(dict.fromkeys(tags)), bool(d.get("transparent", False)),
                bool(d.get("feedback", False)), ss, codec)


def load_path(path) -> Look:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"{path.name}: {e}") from None
    look = from_dict(data, path.parent)
    if look.name != path.stem:
        raise ValueError(f"{path.name}: name {look.name!r} must equal the file stem")
    return look


def names(folder=LOOKS_DIR):
    return sorted(p.stem for p in Path(folder).glob("*.json"))


def load(name: str, folder=LOOKS_DIR) -> Look:
    if not (isinstance(name, str) and _NAME.fullmatch(name)):
        raise ValueError(f"bad look name {name!r}")
    path = Path(folder) / f"{name}.json"
    if not path.is_file():
        raise ValueError(f"no look named {name!r} (have: {', '.join(names(folder))})")
    return load_path(path)
