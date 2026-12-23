"""Reads the video track of a QuickTime / MP4 file: its codec, size, frame rate, and the bytes of each frame as stored.

What it is: the small part of a demuxer that playing Hap clips needs, in plain Python. The index at the end or the start
of the file (`moov`) says where every frame lies; `packets()` seeks there and yields the bytes. It follows the rules
FFmpeg's own reader applies (libavformat/mov.c), edit lists included, and the tests compare the two byte for byte.

What it is not: a decoder, and not a general demuxer. No sound, no fragmented files (`moof`), no compressed index
(`cmov`), no picture data kept in another file. Those, and anything malformed, raise ValueError.
"""
import os
import struct
from fractions import Fraction

MAX_INDEX = 256 * 1024 * 1024                    # bytes of `moov` read into memory
MAX_SAMPLES = 10_000_000
MAX_EDITS = 4096
CONVERT = "convert it once: ffmpeg -i old.mov -c copy -movflags +faststart new.mov"
FRAGMENTED = "a fragmented file; " + CONVERT
NAMES = {"avc1": "h264", "avc3": "h264", "hvc1": "hevc", "hev1": "hevc", "mp4v": "mpeg4", "jpeg": "mjpeg", "av01": "av1", "vp09": "vp9", "apch": "prores",
         "apcn": "prores", "apcs": "prores", "apco": "prores", "ap4h": "prores", "ap4x": "prores", "rle ": "qtrle", "png ": "png",
         "Hap1": "hap", "Hap5": "hap", "HapY": "hap", "HapA": "hap", "HapM": "hap"}


def _boxes(buf, a, b):
    """(type, body start, body end) of the boxes in buf[a:b]."""
    while a + 8 <= b:
        size, kind = struct.unpack_from(">I4s", buf, a)
        head = 8
        if size == 1:
            if a + 16 > b:
                raise ValueError("a box is cut off")
            size, head = struct.unpack_from(">Q", buf, a + 8)[0], 16
        elif size == 0:
            size = b - a
        if size < head or a + size > b:
            raise ValueError(f"the box {kind!r} does not fit in its parent")
        yield kind, a + head, a + size
        a += size


def _find(buf, a, b, *path):
    for want in path:
        hit = next(((x, y) for kind, x, y in _boxes(buf, a, b) if kind == want), None)
        if hit is None:
            return None
        a, b = hit
    return a, b


def _table(buf, box, width, skip=4):
    """The rows of a full box holding a count and then rows of `width` uint32: (count, start of the rows)."""
    a, b = box
    if b - a < skip + 4:
        raise ValueError("a table is cut off")
    n = struct.unpack_from(">I", buf, a + skip)[0]
    if n > MAX_SAMPLES or a + skip + 4 + n * width * 4 > b:
        raise ValueError("a table is longer than its box")
    return n, a + skip + 4


def _rows(buf, box, width):
    n, at = _table(buf, box, width)
    v = struct.unpack_from(f">{n * width}I", buf, at)
    return [v[i:i + width] for i in range(0, len(v), width)]


def _sizes(buf, stbl):
    box = _find(buf, *stbl, b"stsz")
    if box:
        if box[1] - box[0] < 12:
            raise ValueError("the size table is cut off")
        same, n = struct.unpack_from(">II", buf, box[0] + 4)
        if n > MAX_SAMPLES:
            raise ValueError("too many frames")
        if same:
            return [same] * n
        if box[0] + 12 + 4 * n > box[1]:
            raise ValueError("the size table is longer than its box")
        return list(struct.unpack_from(f">{n}I", buf, box[0] + 12))
    box = _find(buf, *stbl, b"stz2")
    if not box or box[1] - box[0] < 12:
        raise ValueError("no table of frame sizes")
    bits, n = struct.unpack_from(">II", buf, box[0] + 4)
    bits &= 0xFF
    body = buf[box[0] + 12:box[1]]
    if bits not in (4, 8, 16) or n > MAX_SAMPLES or len(body) * 8 < n * bits:
        raise ValueError("the size table is damaged")
    if bits == 16:
        return list(struct.unpack_from(f">{n}H", body))
    return list(body[:n]) if bits == 8 else [(body[i >> 1] >> (0 if i & 1 else 4)) & 15 for i in range(n)]


def _offsets(buf, stbl, sizes):
    """Where each frame starts: chunks, and how many frames each holds."""
    box = _find(buf, *stbl, b"stco")
    if box:
        n, at = _table(buf, box, 1)
        chunks = struct.unpack_from(f">{n}I", buf, at)
    else:
        box = _find(buf, *stbl, b"co64")
        if not box:
            raise ValueError("no table of chunk offsets")
        n, at = _table(buf, box, 2)
        chunks = struct.unpack_from(f">{n}Q", buf, at)
    box = _find(buf, *stbl, b"stsc")
    runs = _rows(buf, box, 3) if box else []
    if chunks and not runs:
        raise ValueError("no table of frames per chunk")
    out, r, i = [], 0, 0
    for c, at in enumerate(chunks, 1):
        while r + 1 < len(runs) and c >= runs[r + 1][0]:
            r += 1
        for _ in range(runs[r][1]):
            if i >= len(sizes):
                return out
            out.append(at)
            at += sizes[i]
            i += 1
    return out


def _edits(buf, trak, movie_scale, scale):
    """[(media time, duration)] in the track's own time scale, or [] without an edit list. -1 is an empty edit."""
    box = _find(buf, *trak, b"edts", b"elst")
    if not box:
        return []
    wide = buf[box[0]] == 1
    n, at = _table(buf, box, 5 if wide else 3)
    if n > MAX_EDITS:
        raise ValueError("too many edits")
    out = []
    for i in range(n):
        dur, t = struct.unpack_from(">Qq", buf, at + 20 * i) if wide else struct.unpack_from(">Ii", buf, at + 12 * i)
        out.append((t, (dur * scale + movie_scale // 2) // movie_scale if movie_scale else 0))
    return out


def _apply_edits(times, edits, last):
    """The frames an edit list plays, in order, as FFmpeg's mov_fix_index picks them when every frame is a key frame:
    from the frame at or before the start of each edit to the one that reaches its end."""
    n, out, found = len(times), [], False
    for t, dur in edits:
        if t == -1 and not found:
            continue
        found = True
        lo, hi = 0, n                                     # the last frame that starts at or before t
        while lo < hi:
            mid = (lo + hi) // 2
            lo, hi = (mid + 1, hi) if times[mid] <= t else (lo, mid)
        for i in range(max(0, lo - 1), n):
            out.append(i)
            length = times[i + 1] - times[i] if i + 1 < n else dur
            if times[i] + length >= t + dur:
                break
            if len(out) > MAX_SAMPLES:
                raise ValueError("the edit list plays too many frames")
    return out


class Movie:
    """codec (FFmpeg's name where it is known), width, height, declared (frames the file says it has, 0 if it does not say),
    rate (a Fraction, or None), and packets()."""

    def __init__(self, path):
        self.path = str(path)
        with open(path, "rb") as f:
            moov = self._moov(f)
        self._parse(moov)

    @staticmethod
    def _moov(f):
        end, at, fragmented = f.seek(0, os.SEEK_END), 0, False
        while at + 8 <= end:
            f.seek(at)
            head = f.read(16)
            size, kind = struct.unpack_from(">I4s", head)
            skip = 8
            if size == 1 and len(head) == 16:
                size, skip = struct.unpack_from(">Q", head, 8)[0], 16
            elif size == 0:
                size = end - at
            if size < skip or not all(32 <= c < 127 or c == 0xA9 for c in kind):
                break
            if kind == b"moov":
                if size > MAX_INDEX:
                    raise ValueError("the index of the file is too large")
                if at + size > end:
                    raise ValueError("the file is cut off")
                f.seek(at + skip)
                return f.read(size - skip)
            fragmented |= kind == b"moof"
            at += size
        raise ValueError(FRAGMENTED if fragmented else "not a QuickTime or MP4 file, or it is cut off")

    def _parse(self, buf):
        whole = (0, len(buf))
        kinds = {k for k, _a, _b in _boxes(buf, *whole)}
        if b"cmov" in kinds:
            raise ValueError("its index is compressed; " + CONVERT)
        if b"mvex" in kinds:
            raise ValueError(FRAGMENTED)
        box = _find(buf, *whole, b"mvhd")
        movie_scale = struct.unpack_from(">I", buf, box[0] + (20 if buf[box[0]] == 1 else 12))[0] if box else 0
        for kind, a, b in _boxes(buf, *whole):
            if kind == b"trak":
                h = _find(buf, a, b, b"mdia", b"hdlr")
                if h and buf[h[0] + 8:h[0] + 12] == b"vide":
                    return self._track(buf, (a, b), movie_scale)
        self.codec, self.width, self.height, self.declared, self.rate, self._index = None, 0, 0, 0, None, []

    def _track(self, buf, trak, movie_scale):
        head = _find(buf, *trak, b"mdia", b"mdhd")
        stbl = _find(buf, *trak, b"mdia", b"minf", b"stbl")
        stsd = stbl and _find(buf, *stbl, b"stsd")
        if not head or not stsd:
            raise ValueError("the video track has no description")
        scale = struct.unpack_from(">I", buf, head[0] + (20 if buf[head[0]] == 1 else 12))[0]
        entry = next(_boxes(buf, stsd[0] + 8, stsd[1]), None)
        if entry is None or entry[2] - entry[1] < 28:
            raise ValueError("the video track has no format")
        fourcc = entry[0].decode("latin-1")
        self.codec = NAMES.get(fourcc, fourcc.strip())
        self.width, self.height = struct.unpack_from(">HH", buf, entry[1] + 24)
        dref = _find(buf, *trak, b"mdia", b"minf", b"dinf", b"dref")
        if dref:
            refs = [buf[a + 3] & 1 for _k, a, b in _boxes(buf, dref[0] + 8, dref[1]) if b - a >= 4]
            which = struct.unpack_from(">H", buf, entry[1] + 6)[0]
            if 1 <= which <= len(refs) and not refs[which - 1]:
                raise ValueError("its pictures are kept in another file")
        box = _find(buf, *stbl, b"stts")
        steps = _rows(buf, box, 2) if box else []
        self.declared = sum(n for n, _d in steps)
        ticks = sum(n * d for n, d in steps)
        self.rate = Fraction(scale * self.declared, ticks) if scale and ticks and self.declared else None
        sizes = _sizes(buf, stbl)
        at = _offsets(buf, stbl, sizes)
        self._index = list(zip(at, sizes))
        edits = _edits(buf, trak, movie_scale, scale)
        if edits and self._index:
            times, t = [], 0
            for n, d in steps:
                for _ in range(min(n, len(at) - len(times))):
                    times.append(t)
                    t += d
            while len(times) < len(at):                   # more frames than times: they go on at the last step
                times.append(t)
                t += steps[-1][1] if steps else 0
            self._index = [self._index[i] for i in _apply_edits(times, edits, t)]

    def packets(self, start=0):
        """The stored bytes of frame `start`, `start` + 1, ... The file is opened for this and closed at the end. An empty
        frame is left out, as FFmpeg does; a file that is cut off gives a short last packet or ends with ValueError."""
        index = [e for e in self._index if e[1]]
        with open(self.path, "rb", buffering=0) as f:
            end = f.seek(0, os.SEEK_END)
            for at, size in index[start:]:
                if at >= end:
                    raise ValueError("the file is cut off")
                f.seek(at)
                data = f.read(size)
                while 0 < len(data) < size and at + len(data) < end:       # an unbuffered read may give less
                    more = f.read(size - len(data))
                    if not more:
                        break
                    data += more
                yield data
