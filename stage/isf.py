"""ISF shaders (Interactive Shader Format, isf.video) from the library's `isf` folder: files in, controls out. No GL here.

An ISF file is a GLSL fragment shader (.fs, with an optional .vs of the same name) that starts with a JSON comment saying
what controls, passes and pictures it wants. `scan(folder)` reads every file there into a `Shader`; `load(folder)` also
puts them into the effect and generator registries (stage.effects), under names that start with "isf_", so the panel, the
show files, undo, MIDI, the assistant and the MCP server treat them like the built-in ones. A filter (it has an
`inputImage`) becomes an effect, a shader with no input picture a generator. ISF transitions are recognised and left out.

The files are untrusted text. The JSON is only read as data; a pass's size expression goes through the small parser below
(numbers, + - * / %, brackets, a few functions, $WIDTH, $HEIGHT and the shader's own numbers), never through eval; an
IMPORTED picture must lie inside the isf folder. A file that cannot be used is listed with the reason and skipped.

Drawing is stage.render.isf_gl; trying a file out in a process of its own, so that a broken or endless shader never
touches the show, is stage.isf_check.
"""
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import effects as _fx
from .params import Param

FOLDER = "isf"                            # <library>/isf
MAX_FILES, MAX_DEPTH = 1000, 4            # files read, folders deep
MAX_SOURCE = 1024 * 1024                  # bytes of one .fs or .vs
MAX_INPUTS, MAX_PASSES, MAX_CONTROLS = 64, 32, 96
MAX_IMAGE_BYTES, MAX_IMAGE_SIDE = 32 * 1024 * 1024, 8192
MAX_BUFFER_SIDE = 4096                    # a pass's buffer is never larger than this a side
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff")
LOOP_MAX = 16384                          # turns of all loops together, for one pixel (see guard_loops)
CLOCK = "clock_speed"                     # Stage's own control on every ISF: how fast the shader's TIME runs
NAME_MAX = 32                             # a control name MIDI can learn (stage.midi)


class IsfError(ValueError):
    """The file cannot be used; the text says why, for the person who put it there."""


# ------------------------------------------------------------------------------------------------ size expressions
_TOKEN = re.compile(r"\s*(?:(\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)|(\$?[A-Za-z_]\w*)|([-+*/%(),]))")
_FUNCS = {"floor": (1, math.floor), "ceil": (1, math.ceil), "round": (1, round), "abs": (1, abs), "sqrt": (1, math.sqrt),
          "min": (2, min), "max": (2, max), "pow": (2, math.pow), "mod": (2, math.fmod)}
_EXPR_MAX, _EXPR_DEEP = 400, 40


class SizeExpr:
    """`SizeExpr("floor($WIDTH/4.0)")(dict(WIDTH=1280)) -> 320.0`. Raises IsfError for anything it does not know; a sum
    that cannot be worked out (a division by zero) gives None."""

    def __init__(self, text):
        if isinstance(text, (int, float)) and not isinstance(text, bool):
            text = repr(float(text))
        if not isinstance(text, str) or not text.strip() or len(text) > _EXPR_MAX:
            raise IsfError(f"bad size expression {str(text)[:60]!r}")
        self.text, self.names, self._toks, self._i = text, set(), [], 0
        at, end = 0, len(text.rstrip())
        while at < end:
            m = _TOKEN.match(text, at)
            if not m:
                raise IsfError(f"size expression {text!r}: cannot read {text[at:at + 10]!r}")
            self._toks.append(("n", float(m[1])) if m[1] else ("v", m[2]) if m[2] else ("o", m[3]))
            at = m.end()
        self._toks.append(("end", None))
        self._tree = self._sum(0)
        if self._toks[self._i][0] != "end":
            raise IsfError(f"size expression {text!r}: does not end where it should")
        del self._toks

    def _next(self, kind=None, val=None):
        t = self._toks[self._i]
        if kind is not None and (t[0] != kind or (val is not None and t[1] != val)):
            raise IsfError(f"size expression {self.text!r}: expected {val or kind}")
        self._i += 1
        return t

    def _binary(self, below, ops, deep):
        if deep > _EXPR_DEEP:
            raise IsfError("size expression: too deep")
        left = below(deep + 1)
        while self._toks[self._i][0] == "o" and self._toks[self._i][1] in ops:
            left = (self._next()[1], left, below(deep + 1))
        return left

    def _sum(self, deep):
        return self._binary(self._product, "+-", deep)

    def _product(self, deep):
        return self._binary(self._atom, "*/%", deep)

    def _atom(self, deep):
        if deep > _EXPR_DEEP:
            raise IsfError("size expression: too deep")
        kind, v = self._next()
        if kind == "n":
            return ("num", v)
        if kind == "o" and v in "+-":
            return ("-", ("num", 0.0), self._atom(deep + 1)) if v == "-" else self._atom(deep + 1)
        if kind == "o" and v == "(":
            inner = self._sum(deep + 1)
            self._next("o", ")")
            return inner
        if kind == "v" and v.startswith("$"):
            self.names.add(v[1:])
            return ("var", v[1:])
        if kind == "v" and v in _FUNCS:
            self._next("o", "(")
            args = [self._sum(deep + 1)]
            while self._toks[self._i] == ("o", ","):
                self._next()
                args.append(self._sum(deep + 1))
            self._next("o", ")")
            if len(args) != _FUNCS[v][0]:
                raise IsfError(f"size expression {self.text!r}: {v} takes {_FUNCS[v][0]} value(s)")
            return ("call", v, args)
        raise IsfError(f"size expression {self.text!r}: unknown {v!r}")

    def _eval(self, t, env):
        op = t[0]
        if op == "num":
            return t[1]
        if op == "var":
            return float(env[t[1]])
        if op == "call":
            return float(_FUNCS[t[1]][1](*[self._eval(a, env) for a in t[2]]))
        a, b = self._eval(t[1], env), self._eval(t[2], env)
        return a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a / b if op == "/" else math.fmod(a, b)

    def __call__(self, env):
        try:
            v = self._eval(self._tree, env)
        except (ArithmeticError, ValueError, KeyError, TypeError):
            return None
        return v if math.isfinite(v) else None


# ------------------------------------------------------------------------------------------------ the parts of a file
@dataclass(frozen=True)
class Input:
    name: str                             # the name in the shader
    type: str                             # float bool long event color point2D image audio audioFFT
    controls: tuple = ()                  # the names of its Stage controls (none for pictures and sound)
    values: tuple = ()                    # long: the values the control's steps stand for
    pixels: bool = False                  # a point2D with no range: the control is 0..1, the shader gets pixels
    bins: int = 0                         # sound: how many samples it asked for (0: Stage's choice)


@dataclass(frozen=True)
class Pass:
    target: str = None
    persistent: bool = False
    floating: bool = False
    width: SizeExpr = None
    height: SizeExpr = None


@dataclass
class Shader:
    name: str                             # "isf_<slug>": the registry's name
    label: str
    path: Path
    kind: str                             # filter, generator or transition
    fragment: str                         # GLSL 330, ready to compile
    vertex: str
    inputs: tuple = ()
    passes: tuple = (Pass(),)
    images: dict = field(default_factory=dict)       # sampler name -> checked path
    params: tuple = ()
    credit: str = ""
    what: str = ""
    categories: tuple = ()
    sig: str = ""                         # changes when the file does

    @property
    def targets(self):
        """{buffer name: (persistent, floating)}: what the passes draw into, besides the picture itself."""
        out = {}
        for p in self.passes:
            if p.target:
                a, b = out.get(p.target, (False, False))
                out[p.target] = (a or p.persistent, b or p.floating)
        return out


def _text(v, n):
    return " ".join(str(v).split())[:n] if isinstance(v, str) else ""


def _num(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        try:
            v = float(v)
        except ValueError:
            return None
    try:
        return float(v) if isinstance(v, (int, float)) and math.isfinite(v) and abs(v) < 1e12 else None
    except OverflowError:
        return None


def _nums(v, n):
    return [_num(x) for x in v[:n]] + [None] * (n - len(v)) if isinstance(v, list) else [None] * n


def slug(text, n=40):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:n].strip("_") or "shader"


def control_name(name, used):
    """centerRadiusStart -> center_radius_start: lower case, at most NAME_MAX, not taken yet (MIDI learns such names)."""
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_") or "value"
    if not s[0].isalpha():
        s = "c_" + s
    s, k = s[:NAME_MAX], 2
    base = s
    while s in used:
        tail = f"_{k}"
        s, k = base[:NAME_MAX - len(tail)] + tail, k + 1
    used.add(s)
    return s


_IDENT = re.compile(r"[A-Za-z_]\w*\Z", re.A)
_TYPES = ("float", "bool", "long", "event", "color", "point2D", "image", "audio", "audioFFT")
_OWN_NAMES = {"TIME", "TIMEDELTA", "RENDERSIZE", "DATE", "FRAMEINDEX", "PASSINDEX", "main"}


def _ident(name, what):
    if not isinstance(name, str) or not _IDENT.match(name) or len(name) > 64 or name.startswith("gl_") or "__" in name or name in _OWN_NAMES:
        raise IsfError(f"{what} has no usable name ({str(name)[:40]!r})")
    return name


def _range(lo, hi, dflt, whole=(0.0, 1.0)):
    """A usable lo < hi and a default inside it, from whatever the file gave."""
    lo = lo if lo is not None else min(whole[0], dflt if dflt is not None else whole[0])
    hi = hi if hi is not None else max(whole[1], dflt if dflt is not None else whole[1], lo + 1.0 if lo >= whole[1] else lo)
    if hi < lo:
        lo, hi = hi, lo
    if hi == lo:
        hi = lo + 1.0
    return lo, hi, min(max(dflt if dflt is not None else lo, lo), hi)


def _read_input(raw, used):
    """(Input, its Params) of one INPUTS entry."""
    if not isinstance(raw, dict):
        raise IsfError("an input is not a JSON object")
    name, typ = _ident(raw.get("NAME"), "an input"), raw.get("TYPE")
    if typ not in _TYPES:
        raise IsfError(f"input {name}: unknown type {str(typ)[:20]!r}")
    lo, hi, dflt = raw.get("MIN"), raw.get("MAX"), raw.get("DEFAULT")
    ctl = lambda suffix="": control_name(name + suffix, used)                                    # noqa: E731
    if typ == "image":
        return Input(name, typ), ()
    if typ in ("audio", "audioFFT"):
        n = _num(hi)
        return Input(name, typ, bins=int(min(max(n, 1), 1024)) if n else 0), ()
    if typ == "float":
        a, b, d = _range(_num(lo), _num(hi), _num(dflt))
        c = ctl()
        return Input(name, typ, (c,)), (Param(c, a, b, d),)
    if typ in ("bool", "event"):
        c = ctl()
        return Input(name, typ, (c,)), (Param(c, 0, 1, 1 if typ == "bool" and _num(dflt) else 0, kind="bool"),)
    if typ == "long":
        vals = [int(v) for v in (_num(x) for x in raw["VALUES"][:256]) if v is not None and abs(v) < 2 ** 31] \
            if isinstance(raw.get("VALUES"), list) else []
        d, c = _num(dflt), ctl()
        if len(vals) == 1:
            vals.append(vals[0])
        if vals and vals != list(range(vals[0], vals[0] + len(vals))):        # not a plain run of numbers: the control is the step
            i = vals.index(int(d)) if d is not None and int(d) in vals else 0
            return Input(name, typ, (c,), values=tuple(vals)), (Param(c, 0, len(vals) - 1, i, kind="int"),)
        a, b, d = _range(vals[0], vals[-1], d) if vals else _range(_num(lo), _num(hi), d, (0.0, 10.0))
        a, b = max(round(a), -2 ** 31 + 1), min(round(b), 2 ** 31 - 1)
        b = max(b, a + 1)
        return Input(name, typ, (c,)), (Param(c, a, b, min(max(round(d), a), b), kind="int"),)
    if typ == "color":
        out = []
        for ch, d in zip("rgba", _nums(dflt, 4)):
            out.append(Param(ctl("_" + ch), 0, 1, min(max(d if d is not None else 1.0, 0.0), 1.0)))
        return Input(name, typ, tuple(p.name for p in out)), tuple(out)
    los, his, ds = _nums(lo, 2), _nums(hi, 2), _nums(dflt, 2)                          # point2D
    pixels = None in los + his                                # no range: the shader counts in pixels, the default is 0..1
    out = []
    for ax, a, b, d in zip("xy", los, his, ds):
        if pixels:
            a, b, d = 0.0, 1.0, d if d is not None and 0.0 <= d <= 1.0 else 0.5
        a, b, d = _range(a, b, 0.5 if d is None and a is None and b is None else d)
        out.append(Param(ctl("_" + ax), a, b, d))
    return Input(name, typ, tuple(p.name for p in out), pixels=pixels), tuple(out)


def _flag(raw, key):
    v = raw.get(key, raw.get(key.lower(), False))
    return v is True or v == 1 or (isinstance(v, str) and v.strip().lower() in ("true", "yes", "1"))


def _read_passes(raw, header, numbers):
    if raw is None or raw == []:
        return (Pass(),)
    if not isinstance(raw, list) or len(raw) > MAX_PASSES:
        raise IsfError(f"PASSES must be a list of at most {MAX_PASSES}")
    old = header.get("PERSISTENT_BUFFERS")                    # ISF 1: named beside the passes
    old = set(k for k in old if isinstance(k, str)) if isinstance(old, (list, dict)) else set()
    out = []
    for p in raw:
        if not isinstance(p, dict):
            raise IsfError("a pass is not a JSON object")
        t = p.get("TARGET")
        t = _ident(t, "a pass's target") if t not in (None, "") else None
        sizes = []
        for k in ("WIDTH", "HEIGHT"):
            e = SizeExpr(p[k]) if p.get(k) not in (None, "") else None
            unknown = e.names - {"WIDTH", "HEIGHT"} - numbers if e is not None else ()
            if unknown:
                raise IsfError(f"size expression {e.text!r}: there is no {sorted(unknown)[0]!r}")
            sizes.append(e)
        out.append(Pass(t, _flag(p, "PERSISTENT") or t in old, _flag(p, "FLOAT"), *sizes))
    return tuple(out)


def inside(root, base, rel):
    """The file `rel` names (from the folder `base`), if it is a real file inside `root`, links followed. Else IsfError."""
    if not isinstance(rel, str) or not rel or "\0" in rel or len(rel) > 400:
        raise IsfError("IMPORTED: a picture has no usable PATH")
    try:
        root, p = Path(root).resolve(), (Path(base) / rel.replace("\\", "/")).resolve()
    except (OSError, ValueError, RuntimeError):
        raise IsfError(f"IMPORTED: bad path {rel[:80]!r}") from None
    if not p.is_relative_to(root):
        raise IsfError(f"IMPORTED: {rel[:80]!r} is outside the isf folder")
    if p.suffix.lower() not in IMAGE_TYPES:
        raise IsfError(f"IMPORTED: {rel[:80]!r} is not a picture file")
    if not p.is_file():
        raise IsfError(f"IMPORTED: {rel[:80]!r} is missing")
    if p.stat().st_size > MAX_IMAGE_BYTES:
        raise IsfError(f"IMPORTED: {rel[:80]!r} is too big")
    return p


def _read_images(raw, root, base):
    if raw in (None, [], {}):
        return {}
    rows = [(r.get("NAME"), r) for r in raw if isinstance(r, dict)] if isinstance(raw, list) else \
        list(raw.items()) if isinstance(raw, dict) else None
    if rows is None or len(rows) > 16:
        raise IsfError("IMPORTED must name at most 16 pictures")
    out = {}
    for name, r in rows:
        path = r.get("PATH") if isinstance(r, dict) else None
        if isinstance(path, list) or (isinstance(r, dict) and r.get("TYPE") == "cube"):
            raise IsfError("IMPORTED: cube maps are not supported")
        out[_ident(name, "an imported picture")] = inside(root, base, path)
    return out


def open_image(path):
    """(width, height, RGBA bytes, bottom row first) of an imported picture. IsfError when it cannot be read."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            if max(im.size) > MAX_IMAGE_SIDE:
                raise IsfError(f"IMPORTED: {Path(path).name} is larger than {MAX_IMAGE_SIDE} pixels")
            im = im.convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            return im.width, im.height, im.tobytes()
    except IsfError:
        raise
    except Exception as ex:                                                          # noqa: BLE001
        raise IsfError(f"IMPORTED: {Path(path).name} cannot be read ({type(ex).__name__})") from None


# ------------------------------------------------------------------------------------------------ the GLSL
_UNIFORM = {"float": "float", "bool": "bool", "event": "bool", "long": "int", "color": "vec4", "point2D": "vec2",
            "image": "sampler2D", "audio": "sampler2D", "audioFFT": "sampler2D"}
_MACROS = """#define IMG_NORM_PIXEL(s, p) texture(s, p)
#define IMG_PIXEL(s, p) texture(s, (p) / vec2(textureSize(s, 0)))
#define IMG_THIS_PIXEL(s) texture(s, isf_FragNormCoord)
#define IMG_THIS_NORM_PIXEL(s) texture(s, isf_FragNormCoord)
#define IMG_SIZE(s) vec2(textureSize(s, 0))
#define texture2D texture
#define texture2DLod textureLod
#define vv_FragNormCoord isf_FragNormCoord
int isf_turns = 0;
bool isf_go() { return isf_turns++ < %d; }
""" % LOOP_MAX
_VERT_INIT = """void isf_vertShaderInit() {
    vec2 p = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    isf_FragNormCoord = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
void vv_vertShaderInit() { isf_vertShaderInit(); }
"""


def _head(inputs, samplers):
    lines = ["#version 330", "#extension GL_ARB_gpu_shader5 : enable",        # (its rules let an int stand for a uint, as ISF hosts do)
             "uniform int PASSINDEX;", "uniform int FRAMEINDEX;", "uniform vec2 RENDERSIZE;",
             "uniform float TIME;", "uniform float TIMEDELTA;", "uniform vec4 DATE;"]
    lines += [f"uniform {_UNIFORM[i.type]} {i.name};" for i in inputs]
    return "\n".join(lines + [f"uniform sampler2D {n};" for n in samplers]) + "\n"


_COMMENT = re.compile(r"//(?:[^\n\\]|\\.|\\\n)*|/\*.*?\*/", re.S)
_LOOP = re.compile(r"\b(for|while)\b(\s*)")


def no_comments(src):
    return _COMMENT.sub(lambda m: " " + "\n" * m[0].count("\n"), src)


def guard_loops(src):
    """Every loop of a shader (comments removed) also asks isf_go(), which says no after LOOP_MAX turns. A graphics card
    cannot be interrupted: without this, one endless loop would hold it, and freeze the show, until the system resets it."""
    out, at = [], 0
    while True:
        m = _LOOP.search(src, at)
        if m is None:
            return "".join(out) + src[at:]
        i = m.end()
        if src[i:i + 1] != "(":
            raise IsfError("a loop is written in a way that cannot be read")
        deep, semis, j = 0, [], i
        while j < len(src):
            c = src[j]
            deep += (c == "(") - (c == ")")
            if deep == 0:
                break
            if c == ";" and deep == 1:
                semis.append(j)
            j += 1
        if deep or len(semis) != (2 if m[1] == "for" else 0):
            raise IsfError("a loop is written in a way that cannot be read")
        a, b = (semis[0] + 1, semis[1]) if semis else (i + 1, j)
        cond = src[a:b]
        out.append(src[at:a] + ("isf_go() && (" + cond + ")" if cond.strip() else "isf_go()"))
        out.append(guard_loops(src[b:j]))
        at = j


def _translate(src, stage):
    """The desktop GLSL 1.2 of ISF files -> GLSL 330: same lines, so an error's line number is the file's."""
    src = no_comments(src)
    if re.search(r"\bisf_(go|turns)\b|##", src):
        raise IsfError("it uses a name or a macro that would undo the limit on its loops")
    src = guard_loops(src)
    src = re.sub(r"^[ \t]*#[ \t]*(version|extension)\b.*$", "", src, flags=re.M)
    src = re.sub(r"\b_(\w+?)_imgRect\b", r"vec4(0.0, 0.0, vec2(textureSize(\1, 0)))", src)
    src = re.sub(r"\b_(\w+?)_imgSize\b", r"vec2(textureSize(\1, 0))", src)
    src = re.sub(r"\b_(\w+?)_flip\b", "false", src)
    src = re.sub(r"\bvarying\b", "in" if stage == "fragment" else "out", src)
    return re.sub(r"\bgl_FragColor\b", "isf_FragColor", src)


def sources(body, vert, inputs, samplers):
    head = _head(inputs, samplers)
    fs = head + "in vec2 isf_FragNormCoord;\nout vec4 isf_FragColor;\n" + _MACROS + "#line 1\n" + _translate(body, "fragment")
    if vert is None:
        vert = "void main() { isf_vertShaderInit(); }\n"
    vs = head + "out vec2 isf_FragNormCoord;\n" + _MACROS + _VERT_INIT + "#line 1\n" + _translate(vert, "vertex")
    return fs, vs


# ------------------------------------------------------------------------------------------------ reading files
_HEADER = re.compile(r"\s*/\*(.*?)\*/", re.S)


def _read(path):
    if path.stat().st_size > MAX_SOURCE:
        raise IsfError("the file is too big to be a shader")
    return path.read_bytes().decode("utf-8-sig", "replace").replace("\r\n", "\n").replace("\r", "\n")


def parse(path, root=None, name=None):
    """The Shader in the file `path`. `root` is the isf folder (its own folder when not given). IsfError says what is wrong."""
    path = Path(path)
    root = Path(root) if root is not None else path.parent
    try:
        text = _read(path)
        vp = next((p for p in (path.with_suffix(".vs"), path.with_suffix(".vert")) if p.is_file()), None)
        if vp is not None and not vp.resolve().is_relative_to(root.resolve()):
            raise IsfError("its .vs file is a link to outside the isf folder")
        vert = _read(vp) if vp is not None else None
    except OSError as ex:
        raise IsfError(f"cannot be read ({type(ex).__name__})") from None
    m = _HEADER.match(text)
    if not m:
        raise IsfError("not an ISF file: it does not start with a JSON comment")
    try:
        head = json.loads(m[1])
    except (ValueError, RecursionError) as ex:
        raise IsfError(f"its JSON header cannot be read ({str(ex)[:80]})") from None
    if not isinstance(head, dict):
        raise IsfError("its JSON header is not an object")
    raw = head.get("INPUTS") or []
    if not isinstance(raw, list) or len(raw) > MAX_INPUTS:
        raise IsfError(f"INPUTS must be a list of at most {MAX_INPUTS}")
    used, inputs, params = {"mix", CLOCK}, [], []
    for r in raw:
        i, ps = _read_input(r, used)
        if any(x.name == i.name for x in inputs):
            raise IsfError(f"two inputs are called {i.name}")
        inputs.append(i)
        params += ps
    if len(params) > MAX_CONTROLS:
        raise IsfError(f"more than {MAX_CONTROLS} controls")
    params.append(Param(CLOCK, 0, 4, 1.0))
    passes = _read_passes(head.get("PASSES"), head, {i.name for i in inputs if i.type in ("float", "long", "bool")})
    images = _read_images(head.get("IMPORTED"), root, path.parent)
    names = {i.name for i in inputs}
    samplers = list(dict.fromkeys(p.target for p in passes if p.target)) + list(images)
    if names & set(samplers) or len(set(samplers)) != len(samplers):
        raise IsfError("a buffer, a picture and an input share a name")
    pics = {i.name for i in inputs if i.type == "image"}
    kind = "transition" if {"startImage", "endImage"} <= pics and "progress" in names else "filter" if "inputImage" in pics else "generator"
    body = "\n" * text.count("\n", 0, m.end()) + text[m.end():]
    fs, vs = sources(body, vert, inputs, samplers)
    cats = head.get("CATEGORIES")
    h = hashlib.sha1((fs + "\0" + vs).encode("utf-8", "replace"))
    for p in images.values():
        st = p.stat()
        h.update(f"{p.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    h.update(repr(passes and [(p.target, p.persistent, p.floating, p.width and p.width.text, p.height and p.height.text) for p in passes]).encode())
    return Shader(name=name or _fx.ISF_PREFIX + slug(path.stem), label=_text(path.stem, 48) or "ISF", path=path, kind=kind,
                  fragment=fs, vertex=vs, inputs=tuple(inputs), passes=passes, images=images, params=tuple(params),
                  credit=_text(head.get("CREDIT"), 120), what=_text(head.get("DESCRIPTION"), 200),
                  categories=tuple(_text(c, 40) for c in cats[:8] if isinstance(c, str)) if isinstance(cats, list) else (),
                  sig=h.hexdigest()[:16])


def find(folder):
    """The .fs files under `folder`, in a fixed order: links that lead outside it, hidden files and very deep ones left out."""
    root = Path(folder)
    out = []
    try:
        real = root.resolve()
        for p in sorted(root.rglob("*"), key=lambda p: p.as_posix().lower()):
            rel = p.relative_to(root)
            if p.suffix.lower() in (".fs", ".isf") and len(rel.parts) <= MAX_DEPTH and not any(x.startswith(".") for x in rel.parts) \
                    and p.is_file() and p.resolve().is_relative_to(real):
                out.append(p)
                if len(out) >= MAX_FILES:
                    break
    except OSError:
        pass
    return out


def scan(folder):
    """([Shader], [{name, file, reason}]) of an isf folder. Never raises; no folder is an empty one."""
    root, good, bad, used = Path(folder), [], [], {}
    for p in find(root):
        rel = p.relative_to(root).as_posix()
        name = _fx.ISF_PREFIX + slug(p.stem)
        if name in used:                                      # two files, one name: the later one is told apart by its place
            name += "_" + hashlib.sha1(rel.lower().encode("utf-8", "replace")).hexdigest()[:4]
        used[name] = rel
        try:
            s = parse(p, root, name)
        except IsfError as ex:
            bad.append(dict(name=name, file=rel, reason=str(ex)))
            continue
        except Exception as ex:                                                      # noqa: BLE001  one file never stops the rest
            bad.append(dict(name=name, file=rel, reason=f"cannot be read ({type(ex).__name__})"))
            continue
        good.append(s)
    return good, bad


# ------------------------------------------------------------------------------------------------ the running program
class Library:
    """What is loaded now. Replaced whole by load(), so any thread may read it."""

    def __init__(self, folder=None, shaders=(), issues=()):
        self.folder, self.issues = folder, list(issues)
        self.shaders = {s.name: s for s in shaders}


current = Library()


def load(folder):
    """Read the folder and offer its shaders as effects and generators, in place of any loaded before."""
    global current
    good, bad = scan(folder)
    bad += [dict(name=s.name, file=s.path.name, reason="ISF transitions are not supported yet") for s in good if s.kind == "transition"]
    usable = [s for s in good if s.kind != "transition"]
    entry = lambda s: dict(label=s.label, isf=True, credit=s.credit, what=s.what,                 # noqa: E731
                           params=s.params + ((Param("mix", 0, 1, 1.0),) if s.kind == "filter" else ()))
    new = Library(Path(folder), usable, bad)
    _fx.set_isf({s.name: entry(s) for s in usable if s.kind == "filter"}, {s.name: entry(s) for s in usable if s.kind == "generator"})
    current = new
    return new


def listing(status=None):
    """What the panel and `GET /api/isf` show: every file, what became of it, and why one is not used."""
    lib, status = current, status or {}
    rows = [dict(name=s.name, label=s.label, kind=s.kind, credit=s.credit, controls=len(s.params),
                 **(status.get(s.name) or dict(state="unchecked"))) for s in lib.shaders.values()]
    return dict(folder=FOLDER, shaders=rows, issues=[dict(b) for b in lib.issues])
