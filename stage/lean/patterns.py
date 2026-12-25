"""Moving patterns as Hap loops, made from nothing: for the speed test, which must not depend on what a library holds.

The picture blocks (DXT1) are written directly, so this needs no ffmpeg and no graphics card. A loop costs Stage what a real
720p Hap loop costs: the same bytes on disk, in memory and on the graphics chip, compressed in eight pieces like the ones
EntheoLoom makes itself."""
import struct
from pathlib import Path

import numpy as np
import snappy

CHUNKS = 8


def _box(kind, *parts):
    body = b"".join(parts)
    return struct.pack(">I", len(body) + 8) + kind + body


def _u32(*v):
    return struct.pack(f">{len(v)}I", *v)


def _rgb565(r, g, b):
    return ((r.astype(np.uint16) >> 3) << 11) | ((g.astype(np.uint16) >> 2) << 5) | (b.astype(np.uint16) >> 3)


def frames(size, count, hue=0):
    """The DXT1 bytes of each picture: soft coloured bands that move, over a fine grain, closing after `count` pictures."""
    w, h = size[0] // 4, size[1] // 4
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    grain = np.random.default_rng(hue).integers(0, 1 << 32, (h, w), np.uint32)
    grain[(y.astype(int) // 6) % 2 == 0] &= 0x55555555                       # half of it compresses well, as in a real picture
    out = np.empty((h, w), np.dtype([("a", "<u2"), ("b", "<u2"), ("i", "<u4")]))
    out["i"] = grain
    for k in range(count):
        t = 2 * np.pi * k / count
        waves = [127 + 127 * np.sin(x * 0.05 + np.sin(y * 0.04 + t) * 2 + t + hue * 2.1 + c * 2.1) for c in range(3)]
        hi = _rgb565(*waves)
        out["a"], out["b"] = np.maximum(hi, 0x0841), hi >> 1 & 0x7BEF        # the first colour above the second: four-colour blocks
        yield out.tobytes()


def hap(dxt):
    """One Hap picture in CHUNKS snappy pieces."""
    step = -(-len(dxt) // CHUNKS)
    parts = [snappy.compress(dxt[i:i + step]) for i in range(0, len(dxt), step)]

    def section(kind, body):
        return struct.pack("<I", len(body))[:3] + bytes([kind]) + body
    table = section(0x02, b"\x0b" * len(parts)) + section(0x03, struct.pack(f"<{len(parts)}I", *map(len, parts)))
    body = section(0x01, table) + b"".join(parts)
    return bytes(3) + b"\xcb" + struct.pack("<I", len(body)) + body


def write_mov(path, size, fps, pictures):
    """A QuickTime file with those Hap pictures. Returns how many bytes it has."""
    w, h = size
    with open(path, "wb") as f:
        f.write(_box(b"ftyp", b"qt  ", _u32(512), b"qt  "))
        start = f.tell()
        f.write(_u32(0) + b"mdat")
        at, sizes = [], []
        for p in pictures:
            at.append(f.tell())
            sizes.append(len(p))
            f.write(p)
        end = f.tell()
        f.seek(start)
        f.write(_u32(end - start))
        f.seek(end)
        n = len(sizes)
        entry = _box(b"Hap1", bytes(6), struct.pack(">H", 1), bytes(16), struct.pack(">HH", w, h), _u32(0x480000, 0x480000, 0),
                     struct.pack(">H", 1), bytes(32), struct.pack(">Hh", 24, -1))
        stbl = _box(b"stbl", _box(b"stsd", _u32(0, 1), entry), _box(b"stts", _u32(0, 1, n, 1)), _box(b"stsc", _u32(0, 1, 1, 1, 1)),
                    _box(b"stsz", _u32(0, 0, n, *sizes)), _box(b"stco", _u32(0, n, *at)))
        minf = _box(b"minf", _box(b"vmhd", _u32(1), bytes(8)), _box(b"dinf", _box(b"dref", _u32(0, 1), _box(b"url ", _u32(1)))), stbl)
        mdia = _box(b"mdia", _box(b"mdhd", _u32(0, 0, 0, fps, n), bytes(4)), _box(b"hdlr", _u32(0), b"mhlrvide", bytes(12), b"\0"), minf)
        trak = _box(b"trak", _box(b"tkhd", _u32(1, 0, 0, 1, 0, n), bytes(16), bytes(36), _u32(w << 16, h << 16)), mdia)
        f.write(_box(b"moov", _box(b"mvhd", _u32(0, 0, 0, fps, n, 0x10000), bytes(76)), trak))
        return f.tell()


def make_library(root, loops=3, size=(1280, 720), count=144, fps=30, say=lambda k: None):
    """`loops` pattern loops in a new library folder. Returns their clip ids."""
    from loopkit import library, sidecar
    ids = []
    for k in range(loops):
        say(k)
        p = library.clip_paths(Path(root), f"speed-test-{k + 1}")
        p.dir.mkdir(parents=True, exist_ok=True)
        write_mov(p.video, size, fps, (hap(d) for d in frames(size, count, k)))
        data = sidecar.new_sidecar(video=p.video_name, width=size[0], height=size[1], fps=dict(num=fps, den=1), frames=count, beats=8, codec="hap",
                                   tags=["test"], provenance=dict(program="speed-test", source_name=None))
        sidecar.save(p.sidecar, data)
        ids.append(data["id"])
    return ids
