"""Hap frame parsing and a Hap file reader. Pure Python, numpy-free in the hot path, no OpenGL.

What it is: `parse_frame` turns one Hap packet (Hap, Hap Alpha or Hap Q, single section or the chunked "decode
instructions" layout, snappy or uncompressed) into raw DXT blocks ready for a compressed texture upload, and
`open_hap` demuxes a .mov with PyAV and yields those blocks frame by frame. Anything malformed raises ValueError.

What it is not: it never decodes DXT blocks to RGB, never touches the GPU, and does not support Hap Q Alpha or the
RGTC1 variant (those raise ValueError as unsupported formats).

Layout, from the Hap specification: a section is a 4 byte header (3 byte little endian size, 1 byte type) or an
8 byte header when that size is 0 (a 4 byte size follows). In the type byte the high nibble is the second stage
compressor (0xA none, 0xB snappy, 0xC complex) and the low nibble is the texture format (0xB DXT1, 0xE DXT5,
0xF scaled YCoCg DXT5). A complex section holds a decode instructions container (0x01) with a compressor table
(0x02, one byte per chunk), a size table (0x03, uint32 per chunk) and optionally an offset table (0x04), then the
chunk data.
"""
import os
from fractions import Fraction

import snappy

TEXTURE_FORMATS = {0xB: "hap", 0xE: "hap_alpha", 0xF: "hap_q"}
BLOCK_BYTES = {"hap": 8, "hap_alpha": 16, "hap_q": 16}
MAX_CHUNKS = 4096
MAX_DIMENSION = 8192            # widest or tallest picture accepted
MAX_FRAMES = 100_000            # most frames accepted in one clip


def dxt_size(width, height, fmt):
    """Bytes of one decoded frame: 4x4 blocks, 8 bytes each for DXT1 and 16 for DXT5."""
    return ((width + 3) // 4) * ((height + 3) // 4) * BLOCK_BYTES[fmt]


def _header(buf, off, limit):
    """(size, type, header_len) of the section at `off`. The header must fit before `limit`."""
    if off + 4 > limit:
        raise ValueError("truncated Hap section header")
    size = buf[off] | (buf[off + 1] << 8) | (buf[off + 2] << 16)
    typ = buf[off + 3]
    if size == 0:
        if off + 8 > limit:
            raise ValueError("truncated Hap section header")
        size = int.from_bytes(buf[off + 4:off + 8], "little")
        return size, typ, 8
    return size, typ, 4


def _snappy_length(buf, start, end):
    """Declared uncompressed length of a raw snappy stream (its leading varint), without decompressing."""
    result = shift = 0
    for p in range(start, min(end, start + 5)):
        b = buf[p]
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result
        shift += 7
    raise ValueError("bad snappy length prefix")


def _unsnappy(buf, start, end, declared):
    try:
        out = snappy.uncompress(bytes(buf[start:end]))
    except Exception as e:  # noqa: BLE001  the snappy binding raises several types
        raise ValueError(f"corrupt snappy data: {e}") from None
    if len(out) != declared:
        raise ValueError("snappy data does not match its declared length")
    return out


def parse_frame(packet, width, height):
    """Parse one Hap packet. Returns (texture_format, dxt_bytes) where texture_format is "hap", "hap_alpha" or
    "hap_q" and dxt_bytes has exactly the size of the DXT blocks for width x height. Raises ValueError otherwise."""
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid picture size {width}x{height}")
    buf = memoryview(packet).cast("B") if not isinstance(packet, bytes) else packet
    n = len(buf)
    size, typ, hl = _header(buf, 0, n)
    end = hl + size
    if end > n:
        raise ValueError("Hap section overruns the packet")
    tex = typ & 0x0F
    if tex not in TEXTURE_FORMATS:
        raise ValueError(f"unsupported Hap texture format 0x{tex:X}")
    fmt = TEXTURE_FORMATS[tex]
    expected = dxt_size(width, height, fmt)
    comp = typ >> 4
    if comp == 0xA:
        if size != expected:
            raise ValueError(f"uncompressed section is {size} bytes, expected {expected}")
        return fmt, bytes(buf[hl:end])
    if comp == 0xB:
        declared = _snappy_length(buf, hl, end)
        if declared != expected:
            raise ValueError(f"snappy section declares {declared} bytes, expected {expected}")
        return fmt, _unsnappy(buf, hl, end, expected)
    if comp != 0xC:
        raise ValueError(f"unknown Hap second stage compressor 0x{comp:X}")
    return fmt, _parse_complex(buf, hl, end, expected)


def _parse_complex(buf, start, end, expected):
    csize, ctyp, chl = _header(buf, start, end)
    if ctyp != 0x01:
        raise ValueError("complex Hap frame without a decode instructions container")
    cend = start + chl + csize
    if cend > end:
        raise ValueError("decode instructions overrun the frame")
    comps = sizes = offsets = None
    p = start + chl
    while p < cend:
        s, t, h = _header(buf, p, cend)
        if p + h + s > cend:
            raise ValueError("decode instruction table overruns its container")
        if t == 0x02 and s > MAX_CHUNKS or t in (0x03, 0x04) and s > MAX_CHUNKS * 4:
            raise ValueError(f"too many chunks (decode instruction table of {s} bytes)")
        body = bytes(buf[p + h:p + h + s])
        if t == 0x02:
            comps = list(body)
        elif t == 0x03:
            sizes = _u32s(body)
        elif t == 0x04:
            offsets = _u32s(body)
        p += h + s
    if not comps or sizes is None or len(comps) != len(sizes) or (offsets is not None and len(offsets) != len(sizes)):
        raise ValueError("inconsistent decode instruction tables")
    if len(comps) > MAX_CHUNKS:
        raise ValueError("too many chunks")
    pieces, total, running = [], 0, 0
    for i, (c, s) in enumerate(zip(comps, sizes)):
        o = offsets[i] if offsets is not None else running
        running += s
        a, b = cend + o, cend + o + s
        if b > end:
            raise ValueError("chunk overruns the frame")
        if c == 0x0A:
            declared = s
        elif c == 0x0B:
            declared = _snappy_length(buf, a, b)
        else:
            raise ValueError(f"unknown chunk compressor 0x{c:02X}")
        total += declared
        if total > expected:
            raise ValueError("chunks decompress to more than the texture size")
        pieces.append((c, a, b, declared))
    spans = sorted((a, b) for _, a, b, _ in pieces)
    if any(spans[i][0] < spans[i - 1][1] for i in range(1, len(spans))):
        raise ValueError("Hap chunks overlap (the same bytes would be decompressed more than once)")
    if total != expected:
        raise ValueError(f"chunks decompress to {total} bytes, expected {expected}")
    out = bytearray(expected)
    pos = 0
    for c, a, b, declared in pieces:
        out[pos:pos + declared] = bytes(buf[a:b]) if c == 0x0A else _unsnappy(buf, a, b, declared)
        pos += declared
    return bytes(out)


def _u32s(body):
    if len(body) % 4:
        raise ValueError("size table is not a whole number of uint32")
    return [int.from_bytes(body[i:i + 4], "little") for i in range(0, len(body), 4)]


class HapReader:
    """A Hap .mov: properties plus `iter_frames()` yielding raw DXT bytes. Each iteration demuxes the file afresh,
    so it can be iterated more than once and nothing is held open between iterations."""

    def __init__(self, path, width, height, fps, frames, texture_format, declared_frames=None, warning=None):
        self.path, self.width, self.height = path, width, height
        self.fps, self.frames, self.texture_format = fps, frames, texture_format
        self.declared_frames = frames if declared_frames is None else declared_frames
        self.warning = warning          # set when the packets present differ from the declared frame count
        self.actual_frames = None       # packets really delivered by the last complete `iter_frames`
        self.dxt_size = dxt_size(width, height, texture_format)

    def iter_frames(self, start=0):
        """Yield up to `frames` DXT frames. The file is opened afresh and checked against what `open_hap` saw
        (it may have been replaced). If it holds fewer packets than `frames`, or more, `actual_frames` and `warning`
        say so once the iteration has run to the end. `start` > 0 (a long clip's stream, after a seek) yields
        frames start .. frames-1 only: Hap frames are all key frames, so the demuxer seeks there and the packets
        before `start` are skipped by their time stamps."""
        if start:
            yield from self._iter_from(int(start))
            return
        import av
        try:
            container = av.open(str(self.path))
        except (av.error.FFmpegError, OSError) as e:
            raise ValueError(f"cannot open {self.path}: {e}") from None
        try:
            if not container.streams.video:
                raise ValueError(f"{self.path} changed on disk: it no longer has a video stream")
            stream = container.streams.video[0]
            cc = stream.codec_context
            if cc.name != "hap" or (cc.width, cc.height) != (self.width, self.height):
                raise ValueError(f"{self.path} changed on disk: now {cc.name} {cc.width}x{cc.height}, "
                                 f"was hap {self.width}x{self.height}")
            produced, extra = 0, False
            for pkt in container.demux(stream):
                if not pkt.size:
                    continue
                if produced >= self.frames:     # more packets than the count taken at open (or than the cap)
                    extra = True
                    break
                fmt, data = parse_frame(bytes(pkt), self.width, self.height)
                if fmt != self.texture_format:
                    raise ValueError("texture format changes inside the file")
                if len(data) != self.dxt_size:
                    raise ValueError(f"frame {produced} decoded to {len(data)} bytes, expected {self.dxt_size} "
                                     f"for {self.width}x{self.height}")
                produced += 1
                yield data
            self.actual_frames = produced
            if produced < self.frames:
                self.warning = f"file declares {self.frames} frames but contains {produced}, using {produced}"
            elif extra and not self.warning:
                self.warning = (f"file has more packets than the {self.frames} frames declared, "
                                f"only the first {self.frames} are used")
        except av.error.FFmpegError as e:
            raise ValueError(f"cannot read {self.path}: {e}") from None
        finally:
            container.close()

    def _iter_from(self, start):
        import av
        if start >= self.frames:
            return
        try:
            container = av.open(str(self.path))
        except (av.error.FFmpegError, OSError) as e:
            raise ValueError(f"cannot open {self.path}: {e}") from None
        try:
            stream = container.streams.video[0]
            tb = stream.time_base
            rate = float(self.fps)
            seekable = bool(tb) and rate > 0
            if seekable:
                try:
                    container.seek(int(start / rate / float(tb)), stream=stream, backward=True, any_frame=True)
                except av.error.FFmpegError:
                    seekable = False
            idx = None
            for pkt in container.demux(stream):
                if not pkt.size:
                    continue
                if idx is None:                         # the first packet after the seek says where we are
                    idx = int(round(float(pkt.pts * tb) * rate)) if (seekable and pkt.pts is not None) else 0
                else:
                    idx += 1
                if idx < start:
                    continue
                if idx >= self.frames:
                    break
                fmt, data = parse_frame(bytes(pkt), self.width, self.height)
                if fmt != self.texture_format or len(data) != self.dxt_size:
                    raise ValueError(f"frame {idx} of {self.path} does not match the file's format")
                yield data
        except av.error.FFmpegError as e:
            raise ValueError(f"cannot read {self.path}: {e}") from None
        finally:
            container.close()

    def close(self):
        """Nothing to release (kept so readers and loaders share one interface)."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_hap(path, max_total_bytes=None):
    """Open a Hap .mov and return a HapReader. ValueError if the file is not Hap, is unreadable, or declares a
    size that is out of range (width or height over MAX_DIMENSION or not a positive multiple of 4, a frame count
    over MAX_FRAMES, or decoded frames x frame size over `max_total_bytes` when given). FileNotFoundError if it does
    not exist. Only the first packet is read here: the frame count is the one the file declares (counted by reading
    every packet only when the file does not declare one). `iter_frames` then reconciles it with the packets it
    really finds and says so in `reader.warning` / `reader.actual_frames` (a difference is not a failure)."""
    import av
    if not os.path.exists(path):
        raise FileNotFoundError(str(path))
    try:
        container = av.open(str(path))
    except (av.error.FFmpegError, OSError) as e:
        raise ValueError(f"not a readable media file: {path} ({e})") from None
    try:
        if not container.streams.video:
            raise ValueError(f"{path} has no video stream, so it is not a Hap file")
        s = container.streams.video[0]
        name = s.codec_context.name
        if name != "hap":
            raise ValueError(f"{path} is {name!r} video, not Hap")
        width, height = s.codec_context.width, s.codec_context.height
        if width <= 0 or height <= 0:
            raise ValueError("Hap file with no picture size")
        if width > MAX_DIMENSION or height > MAX_DIMENSION or width % 4 or height % 4:
            raise ValueError(f"Hap picture size {width}x{height} is not allowed: each side must be a multiple of 4 "
                             f"and at most {MAX_DIMENSION}")
        declared = int(s.frames or 0)
        if declared > MAX_FRAMES:
            raise ValueError(f"Hap file declares {declared} frames, more than the limit of {MAX_FRAMES}")
        rate = s.average_rate or s.base_rate
        if not rate:
            raise ValueError("Hap file with no frame rate")
        first, count, capped = None, 0, False
        for pkt in container.demux(s):
            if pkt.size:
                if first is None:
                    first = bytes(pkt)
                    count = 1
                    if declared:                # start decoding at once on the declared count; iter_frames
                        break                   # reconciles it with the packets it really finds
                    continue
                if count >= MAX_FRAMES:
                    capped = True
                    break
                count += 1
        if first is None:
            raise ValueError("Hap file with no frames")
        if declared:
            count = declared
        _, typ, _ = _header(first, 0, len(first))
        tex = typ & 0x0F
        if tex not in TEXTURE_FORMATS:
            raise ValueError(f"unsupported Hap texture format 0x{tex:X}")
        if max_total_bytes is not None:
            total = dxt_size(width, height, TEXTURE_FORMATS[tex]) * count
            if total > max_total_bytes:
                raise ValueError(f"Hap clip decodes to {total} bytes ({count} frames of "
                                 f"{dxt_size(width, height, TEXTURE_FORMATS[tex])} bytes, {width}x{height}), "
                                 f"more than the limit of {int(max_total_bytes)} bytes")
        fmt, _ = parse_frame(first, width, height)
        warning = None
        if capped:
            warning = f"file has more than {MAX_FRAMES} frames, only the first {MAX_FRAMES} are used"
        return HapReader(path, width, height, Fraction(rate), count, fmt, declared or None, warning)
    except av.error.FFmpegError as e:
        raise ValueError(f"cannot read {path}: {e}") from None
    finally:
        container.close()
