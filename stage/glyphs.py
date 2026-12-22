"""Fonts for the text layers: which fonts this PC has, which one draws a letter, and letters as signed distances.

Everything here runs on a worker thread (stage.render.textlayer) or an HTTP thread, never on the render thread. Fonts
are read with Pillow (FreeType); the few tables Pillow does not show (names, the character map) are read here.

A letter is drawn once, as the distance to its outline in em (positive inside), and is sharp at any size up to a
few times the size it was made at; its outline, glow and soft shadow come from the same distances.

Nothing leaves this computer: fonts are read from the system's font folders and from stage/textfonts.
"""
import logging
import math
import os
import struct
import sys
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .text import DEFAULT_FONT

log = logging.getLogger("stage.glyphs")
BUNDLED_DIR = Path(__file__).resolve().parent / "textfonts"
# name -> (file, weight of a variable font or None). SIL Open Font License 1.1, texts beside the files.
BUNDLED = OrderedDict([("Montserrat", ("Montserrat-wght.ttf", 400)), ("Montserrat Bold", ("Montserrat-wght.ttf", 700)),
                       ("Montserrat Black", ("Montserrat-wght.ttf", 900)), ("Bebas Neue", ("BebasNeue-Regular.ttf", None))])
# asked in this order for a letter the chosen font does not have
BOLD_FALLBACKS = ("Segoe UI Bold", "Arial Bold", "Yu Gothic Bold", "Microsoft YaHei Bold", "Malgun Gothic Bold", "Microsoft JhengHei Bold",
                  "Nirmala UI Bold", "Leelawadee UI Bold", "Helvetica Bold", "DejaVu Sans Bold", "Noto Sans Bold")     # first, for a heavy font
FALLBACKS = ("Segoe UI", "Segoe UI Symbol", "Arial", "Arial Unicode MS", "Yu Gothic", "MS Gothic", "Microsoft YaHei",
             "Malgun Gothic", "Microsoft JhengHei", "Nirmala UI", "Leelawadee UI", "Ebrima", "Segoe UI Emoji", "Segoe UI Historic",
             "Cambria Math", "Helvetica", "Hiragino Sans", "Apple Symbols", "DejaVu Sans", "Noto Sans", "Noto Sans CJK JP",
             "Noto Sans Symbols2")
EXTS = (".ttf", ".otf", ".ttc", ".otc")
PAD = 0.42                       # em of distances kept around a letter: the widest glow, outline or shadow
MAX_FONT_BYTES = 64 * 1024 * 1024


# ------------------------------------------------------------------------------------------------ font files

def _table_dir(f, index):
    f.seek(0)
    head = f.read(12)
    base = 0
    if head[:4] == b"ttcf":
        n = struct.unpack(">I", head[8:12])[0]
        if not 0 <= index < min(n, 64):
            raise ValueError("no such face")
        f.seek(12 + 4 * index)
        base = struct.unpack(">I", f.read(4))[0]
    f.seek(base)
    h = f.read(12)
    if h[:4] not in (b"\0\1\0\0", b"OTTO", b"true"):
        raise ValueError("not a font")
    n = struct.unpack(">H", h[4:6])[0]
    raw = f.read(16 * n)
    return {raw[i:i + 4]: struct.unpack(">II", raw[i + 8:i + 16]) for i in range(0, len(raw) - 15, 16)}


def _faces(f):
    f.seek(0)
    head = f.read(12)
    return min(struct.unpack(">I", head[8:12])[0], 64) if head[:4] == b"ttcf" else 1


def _read(f, tables, tag, limit=8 * 1024 * 1024):
    if tag not in tables:
        return b""
    off, n = tables[tag]
    f.seek(off)
    return f.read(min(n, limit))


def face_name(name):
    """The full name ("Arial Bold") from a `name` table, English if there is one."""
    if len(name) < 6:
        return None
    _, n, so = struct.unpack(">HHH", name[:6])
    best = {}
    for i in range(n):
        rec = name[6 + 12 * i:18 + 12 * i]
        if len(rec) < 12:
            break
        plat, enc, lang, nid, ln, off = struct.unpack(">HHHHHH", rec)
        if nid not in (1, 2, 4, 16, 17):
            continue
        raw = name[so + off:so + off + ln]
        if plat == 3 or plat == 0:
            s, rank = raw.decode("utf-16-be", "replace"), 3 if lang == 0x409 else 2 if plat == 0 else 1
        elif plat == 1 and enc == 0:
            s, rank = raw.decode("mac-roman", "replace"), 2 if lang == 0 else 0
        else:
            continue
        s = s.strip("\0 ").strip()
        if s and rank > best.get(nid, (-1, ""))[0]:
            best[nid] = (rank, s)
    get = lambda k: best.get(k, (0, ""))[1]                                    # noqa: E731
    fam, sub = get(16) or get(1), get(17) or get(2)
    if not fam:
        return get(4) or None
    if sub.lower() in ("", "regular", "normal", "book", "roman") or fam.lower().endswith(" " + sub.lower()):
        return fam
    return f"{fam} {sub}"


def read_names(path):
    """[(name, face index)] of a font file; [] when it cannot be read."""
    out = []
    try:
        with open(path, "rb") as f:
            for i in range(_faces(f)):
                nm = face_name(_read(f, _table_dir(f, i), b"name", 1024 * 1024))
                if nm and not nm.startswith("."):
                    out.append((nm[:80], i))
    except (OSError, ValueError, struct.error):
        pass
    return out


def read_cmap(path, index=0):
    """The characters a font has: a sorted array of code points (formats 4 and 12 cover every Unicode font)."""
    with open(path, "rb") as f:
        cm = _read(f, _table_dir(f, index), b"cmap")
    best = None
    for i in range(struct.unpack(">H", cm[2:4])[0]):
        plat, enc, off = struct.unpack(">HHI", cm[4 + 8 * i:12 + 8 * i])
        fmt = struct.unpack(">H", cm[off:off + 2])[0]
        rank = (2 if fmt == 12 else 1 if fmt == 4 else 0) if plat in (0, 3) and not (plat == 0 and enc == 5) else 0
        if plat == 3 and enc == 0:
            rank = 0.5 if fmt == 4 else 0                 # a symbol font: its letters sit at U+F0xx, FreeType maps them
        if rank and (best is None or rank > best[0]):
            best = (rank, off, fmt)
    if best is None:
        return np.zeros(0, np.uint32)
    rank, off, fmt = best
    parts = []
    if fmt == 12:
        n = struct.unpack(">I", cm[off + 12:off + 16])[0]
        g = np.frombuffer(cm, ">u4", min(n, (len(cm) - off - 16) // 12) * 3, off + 16).reshape(-1, 3)
        parts = [np.arange(a, min(int(b), 0x10FFFF) + 1, dtype=np.uint32) for a, b, _ in g if a <= b and b - a < 0x20000]
    else:
        n = struct.unpack(">H", cm[off + 6:off + 8])[0] // 2
        u = lambda k, t=">u2": np.frombuffer(cm, t, n, off + 14 + k).astype(np.int64)        # noqa: E731
        end, start, delta = u(0), u(2 * n + 2), u(4 * n + 2)
        ro_at = off + 14 + 6 * n + 2
        ro = np.frombuffer(cm, ">u2", n, ro_at).astype(np.int64)
        for k in range(n):
            a, b = int(start[k]), int(end[k])
            if a > b or a == 0xFFFF:
                continue
            cps = np.arange(a, b + 1, dtype=np.int64)
            if ro[k] == 0:
                gid = (cps + delta[k]) & 0xFFFF
            else:
                at = ro_at + 2 * k + ro[k] + 2 * (cps - a)
                ok = at + 1 < len(cm)
                gid = np.zeros(len(cps), np.int64)
                buf = np.frombuffer(cm, np.uint8)
                gid[ok] = buf[at[ok]].astype(np.int64) * 256 + buf[at[ok] + 1]
                gid = np.where(gid != 0, (gid + delta[k]) & 0xFFFF, 0)
            parts.append(cps[gid != 0].astype(np.uint32))
        if rank == 0.5 and parts:
            parts += [p - 0xF000 for p in parts if len(p) and p[0] >= 0xF000 and p[-1] <= 0xF0FF]
    return np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.uint32)


def font_dirs():
    if sys.platform == "win32":
        win = os.environ.get("WINDIR", r"C:\Windows")
        loc = os.environ.get("LOCALAPPDATA")
        return [Path(win) / "Fonts"] + ([Path(loc) / "Microsoft" / "Windows" / "Fonts"] if loc else [])
    if sys.platform == "darwin":
        return [Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path.home() / "Library" / "Fonts"]
    return [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path.home() / ".local" / "share" / "fonts", Path.home() / ".fonts"]


class FontBook:
    """The fonts on offer: the bundled ones and the installed ones, by name. The system folders are read once, on
    first need, on the thread that asks (never the render thread)."""

    def __init__(self, dirs=None):
        self._dirs = dirs
        self._lock = threading.Lock()
        self._map = None                                  # lower case name -> (name, path, index, weight)

    def _scan(self):
        with self._lock:
            if self._map is not None:
                return self._map
            out = {}
            for d in (font_dirs() if self._dirs is None else self._dirs):
                try:
                    files = sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in EXTS)
                except OSError:
                    continue
                for p in files:
                    for name, i in read_names(p):
                        out.setdefault(name.lower(), (name, p, i, None))
            for name, (file, w) in BUNDLED.items():       # the bundled file wins: the same picture on every PC
                out[name.lower()] = (name, BUNDLED_DIR / file, 0, w)
            self._map = out
            return out

    def names(self):
        """Every font's name: the bundled ones first, then the installed ones in order."""
        m = self._scan()
        own = [n for n in BUNDLED]
        return own + sorted((v[0] for k, v in m.items() if v[0] not in BUNDLED), key=str.lower)

    def find(self, name):
        """(name, path, index, weight), or None. A bundled font is found without reading the system's folders."""
        key = (name or DEFAULT_FONT).strip().lower()
        for n, (file, w) in BUNDLED.items():
            if n.lower() == key:
                return n, BUNDLED_DIR / file, 0, w
        return self._scan().get(key)


_BOOK = FontBook()


def book():
    return _BOOK


# ------------------------------------------------------------------------------------------------ letters as distances

def _signed(cov, reach):
    """Signed distance in pixels (positive inside) from a coverage picture (0..1). Every pixel the outline runs through
    gives one point of the outline (from its coverage and the way the coverage rises there); every pixel then takes the
    nearest of those points, looked for along one axis and then the other."""
    h, w = cov.shape
    full, none = cov >= 1.0, cov <= 0.0
    seed = ~(full | none)
    hard = np.zeros_like(seed)                            # an outline exactly between two pixels has no part-covered one
    hard[1:] |= full[1:] & none[:-1]
    hard[:-1] |= full[:-1] & none[1:]
    hard[:, 1:] |= full[:, 1:] & none[:, :-1]
    hard[:, :-1] |= full[:, :-1] & none[:, 1:]
    seed |= hard
    p = np.pad(cov, 1, mode="edge")
    gx = p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:] - p[:-2, :-2] - 2 * p[1:-1, :-2] - p[2:, :-2]
    gy = p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:] - p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:]
    n = np.maximum(np.hypot(gx, gy), 1e-6)
    e = (cov - np.float32(0.5)) / n
    yy, xx = np.arange(h, dtype=np.float32)[:, None], np.arange(w, dtype=np.float32)[None, :]
    far = np.float32(1e5)
    px = np.where(seed, xx - gx * e, far).astype(np.float32)      # the outline's point
    py = np.where(seed, yy - gy * e, far).astype(np.float32)
    best = np.square(px - xx) + np.square(py - yy)
    for ax in (0, 1):
        x0, y0 = px.copy(), py.copy()
        for k in range(1, min(reach, cov.shape[ax] - 1) + 1):
            lo, hi = slice(k, None), slice(None, -k)
            for to, of in ((lo, hi), (hi, lo)):
                to, of = ((to, slice(None)), (of, slice(None))) if ax == 0 else ((slice(None), to), (slice(None), of))
                cx, cy = x0[of], y0[of]
                c = np.square(cx - (xx if ax == 0 else xx[to]))
                c += np.square(cy - (yy[to] if ax == 0 else yy))
                m = c < best[to]
                np.copyto(best[to], c, where=m)
                np.copyto(px[to], cx, where=m)
                np.copyto(py[to], cy, where=m)
    d = np.minimum(np.sqrt(best), np.float32(reach))
    return np.where(cov >= 0.5, d, -d)


NEAR = 8                         # pixels round the outline measured at full size


def distances(cov, reach):
    """Signed distances in pixels out to `reach`: measured at full size near the outline, and from the picture at half its
    size (and that one's half, and so on) further away, where only a glow or a wide outline reads them. Makes a big
    letter about twenty times cheaper than one pass over everything."""
    cov = np.asarray(cov, np.float32)
    if reach <= 2 * NEAR:
        return _signed(cov, reach)
    h, w = cov.shape
    p = np.pad(cov, ((0, h % 2), (0, w % 2)))
    half = 0.25 * (p[0::2, 0::2] + p[1::2, 0::2] + p[0::2, 1::2] + p[1::2, 1::2])
    far = 2.0 * distances(half, reach // 2 + 1)
    # bilinear, back to full size (half's pixel centres lie at 2 i + 0.5)
    yy, xx = np.clip((np.arange(h) - 0.5) / 2.0, 0, far.shape[0] - 1), np.clip((np.arange(w) - 0.5) / 2.0, 0, far.shape[1] - 1)
    y0, x0 = np.floor(yy).astype(int), np.floor(xx).astype(int)
    y1, x1 = np.minimum(y0 + 1, far.shape[0] - 1), np.minimum(x0 + 1, far.shape[1] - 1)
    fy, fx = (yy - y0).astype(np.float32)[:, None], (xx - x0).astype(np.float32)[None, :]
    rows = far[y0] * (1 - fy) + far[y1] * fy
    out = rows[:, x0] * (1 - fx) + rows[:, x1] * fx
    ys, xs = np.nonzero(cov.any(1))[0], np.nonzero(cov.any(0))[0]
    if len(ys):                                           # only round the ink: the rest of the picture is far away
        m = NEAR + 1
        box = np.s_[max(ys[0] - m, 0):ys[-1] + m + 1, max(xs[0] - m, 0):xs[-1] + m + 1]
        d = _signed(cov[box], NEAR)
        t = np.clip((np.abs(d) - (NEAR - 3)) / 2.0, 0.0, 1.0)
        out[box] = d * (1.0 - t) + out[box] * t
    return np.clip(out, -float(reach), float(reach))


class Face:
    """One font at any size: which characters it has, how wide its letters are (in em), and a letter as distances."""

    def __init__(self, name, path, index=0, weight=None):
        self.name, self.path, self.index, self.weight = name, str(path), index, weight
        if os.path.getsize(self.path) > MAX_FONT_BYTES:
            raise ValueError("the font file is too large")
        self._chars = read_cmap(self.path, index)
        self._sizes = OrderedDict()
        self._unit = self._font(1000)
        self._adv = {}
        b = self._unit.getbbox("H", anchor="ls")
        self.cap = -b[1] / 1000.0 if b and b[1] < 0 else 0.7

    def _font(self, px):
        f = self._sizes.get(px)
        if f is None:
            from PIL import ImageFont
            f = ImageFont.truetype(self.path, px, index=self.index, layout_engine=ImageFont.Layout.BASIC)
            if self.weight is not None:
                f.set_variation_by_axes([self.weight])
            self._sizes[px] = f
            while len(self._sizes) > 4:
                self._sizes.pop(next(k for k in self._sizes if k != 1000))
        return f

    def has(self, cluster):
        for ch in cluster:
            if ch in "\u200c\u200d\ufe0e\ufe0f":
                continue
            i = int(np.searchsorted(self._chars, ord(ch)))
            if i >= len(self._chars) or self._chars[i] != ord(ch):
                return False
        return True

    def advance(self, cluster):
        w = self._adv.get(cluster)
        if w is None:
            w = self._adv[cluster] = self._unit.getlength(_drawn(cluster)) / 1000.0
        return w

    def glyph(self, cluster, px):
        """(distances in em as float16, rows from the top; left, top: where its corner sits from the pen, in em, y up), or None
        for a letter with no ink."""
        from PIL import Image, ImageDraw
        f, s = self._font(px), _drawn(cluster)
        x0, y0, x1, y1 = (int(v) for v in f.getbbox(s, anchor="ls"))
        if x1 <= x0 or y1 <= y0:
            return None
        if (x1 - x0) > 12 * px or (y1 - y0) > 12 * px:
            raise ValueError("a letter of this font is far too large")
        pad = int(math.ceil(PAD * px)) + 1
        im = Image.new("L", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), 0)
        ImageDraw.Draw(im).text((pad - x0, pad - y0), s, fill=255, font=f, anchor="ls")
        d = distances(np.asarray(im, np.float32) / 255.0, pad) / px
        return d.astype(np.float16), (x0 - pad) / px, (pad - y0) / px


def _drawn(cluster):
    return "".join(ch for ch in cluster if ch not in "\u200c\u200d\ufe0e\ufe0f")


class Faces:
    """The faces in use, opened once each. `resolve` picks the font of a letter: the chosen one, else the first
    fallback that has it, else a plain box."""

    KEEP = 24

    def __init__(self, fonts=None):
        self.book = fonts or book()
        self._open = OrderedDict()
        self._fall = {}

    def face(self, name):
        """The named font's Face, or None (not on this computer, or it cannot be read)."""
        key = (name or DEFAULT_FONT).lower()
        if key in self._open:
            self._open.move_to_end(key)
            return self._open[key]
        hit = self.book.find(name)
        face = None
        if hit is not None:
            try:
                face = Face(*hit)
            except Exception as ex:                       # a damaged font file is a missing font, never an error in the show
                log.warning("font %s cannot be read: %s", hit[0], type(ex).__name__)
        self._open[key] = face
        while len(self._open) > self.KEEP:
            self._open.popitem(last=False)
        return face

    def main(self, name):
        """(face, missing): the named font, or the bundled default with missing True."""
        f = self.face(name)
        return (f, False) if f is not None else (self.face(DEFAULT_FONT), True)

    def _others(self, face):
        heavy = any(w in face.name.lower() for w in ("bold", "black", "heavy", "impact", "bebas"))
        return (DEFAULT_FONT,) + (BOLD_FALLBACKS if heavy else ()) + FALLBACKS

    def word(self, face, letters):
        """[(face, letter to draw, found)] for the letters of one word: all from one font when any font has them all."""
        if not all(face.has(c) for c in letters):
            for name in self._others(face):
                f = self.face(name)
                if f is not None and all(f.has(c) for c in letters):
                    return [(f, c, True) for c in letters]
        return [self.resolve(face, c) for c in letters]

    def resolve(self, face, cluster):
        """(face, cluster to draw, found)."""
        if face.has(cluster):
            return face, cluster, True
        hit = self._fall.get((face.name, cluster))
        if hit is None:
            hit = ()
            for name in self._others(face):
                f = self.face(name)
                if f is not None and f.has(cluster):
                    hit = (f, cluster, True)
                    break
            if not hit and len(cluster) > 1:              # a mark no font has: the letter without it
                f, c, ok = self.resolve(face, cluster[0])
                hit = (f, c, False)
            if not hit:
                for f in (face, self.face(DEFAULT_FONT), self.face("Segoe UI Symbol")):
                    if f is not None and f.has("\u25a1"):
                        hit = (f, "\u25a1", False)
                        break
                else:
                    hit = (face, "?", False)
            if len(self._fall) > 4000:
                self._fall.clear()
            self._fall[(face.name, cluster)] = hit
        return hit
