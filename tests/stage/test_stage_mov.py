"""stage.decode.mov: the bytes of every frame, compared with FFmpeg's own reader (PyAV) on every layout of the index that
QuickTime allows for a Hap clip, on hostile files, and (MOV_CORPUS=folder) on a whole library of real clips."""
import hashlib
import os
import random
import struct
import subprocess
import sys
import zlib
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import encode as lk_encode  # noqa: E402
from stage.decode import hap  # noqa: E402
from stage.decode.mov import Movie  # noqa: E402

av = pytest.importorskip("av")


def box(kind, *parts):
    body = b"".join(parts)
    return struct.pack(">I", len(body) + 8) + kind + body


def full(kind, *parts, version=0):
    return box(kind, bytes([version, 0, 0, 0]), *parts)


def u32(*v):
    return struct.pack(f">{len(v)}I", *v)


def movie(frames, *, w=8, h=8, scale=2400, steps=None, per_chunk=(1,), co64=False, stz=0, same=False, edits=None, wide_edits=False, front=False,
          audio_first=False, long_mdat=False, fourcc=b"Hap1", movie_scale=600, gap=0, extra=()):
    """A QuickTime file with these frames. `steps`: stts rows; `per_chunk`: frames per chunk, repeating the last; `gap`: junk between chunks."""
    steps = steps or [(len(frames), 100)]
    chunks, i, k = [], 0, 0
    while i < len(frames):
        n = per_chunk[min(k, len(per_chunk) - 1)]
        chunks.append(frames[i:i + n])
        i, k = i + n, k + 1
    sizes = [len(f) for f in frames]
    if stz == 4:
        nib = [s & 15 for s in sizes] + [0] * (len(sizes) & 1)
        size_box = full(b"stz2", u32(4, len(sizes)), bytes(a << 4 | b for a, b in zip(nib[::2], nib[1::2])))
    elif stz:
        size_box = full(b"stz2", u32(stz, len(sizes)), struct.pack(f">{len(sizes)}{'H' if stz == 16 else 'B'}", *sizes))
    else:
        size_box = full(b"stsz", u32(sizes[0], len(sizes))) if same else full(b"stsz", u32(0, len(sizes)), u32(*sizes))
    runs = [(c + 1, len(x), 1) for c, x in enumerate(chunks) if c == 0 or len(x) != len(chunks[c - 1])]

    def index(base):
        at, offs = base, []
        for c in chunks:
            offs.append(at)
            at += sum(map(len, c)) + gap
        entry = box(fourcc, bytes(6), struct.pack(">H", 1), bytes(16), struct.pack(">HH", w, h), u32(0x480000, 0x480000, 0), struct.pack(">H", 1), bytes(32),
                    struct.pack(">Hh", 24, -1))
        stbl = box(b"stbl", full(b"stsd", u32(1), entry), full(b"stts", u32(len(steps)), *[u32(*s) for s in steps]), full(b"stsc", u32(len(runs)), *[u32(*r) for r in runs]),
                   size_box, full(b"co64", u32(len(offs)), struct.pack(f">{len(offs)}Q", *offs)) if co64 else full(b"stco", u32(len(offs)), u32(*offs)))
        ticks = sum(n * d for n, d in steps)
        dinf = box(b"dinf", full(b"dref", u32(1), box(b"url ", b"\0\0\0\1")))
        mdia = box(b"mdia", full(b"mdhd", u32(0, 0, scale, ticks), bytes(4)), full(b"hdlr", b"mhlrvide", bytes(12), b"\0"),
                   box(b"minf", full(b"vmhd", bytes(8)), dinf, stbl))
        el = b""
        if edits:
            rows = [struct.pack(">Qqi", d, t, 0x10000) if wide_edits else struct.pack(">Iii", d, t, 0x10000) for t, d in edits]
            el = box(b"edts", full(b"elst", u32(len(rows)), *rows, version=1 if wide_edits else 0))
        dur = ticks * movie_scale // scale
        tkhd = full(b"tkhd", u32(0, 0, 1, 0, dur), bytes(8), bytes(8), bytes(36), u32(w << 16, h << 16))
        sound = box(b"trak", full(b"tkhd", u32(0, 0, 2, 0, dur), bytes(60)), box(b"mdia", full(b"mdhd", u32(0, 0, 48000, 0), bytes(4)), full(b"hdlr", b"mhlrsoun", bytes(13)),
                    box(b"minf", full(b"smhd", bytes(4)), dinf, box(b"stbl", full(b"stsd", u32(1), box(b"sowt", bytes(6), struct.pack(">H", 1), bytes(8), struct.pack(">HHHH", 2, 16, 0, 0), u32(48000 << 16))),
                        full(b"stts", u32(0)), full(b"stsc", u32(0)), full(b"stsz", u32(0, 0)), full(b"stco", u32(0))))))
        tracks = (sound if audio_first else b"") + box(b"trak", tkhd, el, mdia)
        return box(b"moov", full(b"mvhd", u32(0, 0, movie_scale, dur), u32(0x10000), bytes(76)), tracks)
    data = b"".join(b"".join(c) + b"\xAA" * gap for c in chunks)
    ftyp = box(b"ftyp", b"qt  ", u32(512), b"qt  ") + b"".join(extra)
    mdat = (u32(1) + b"mdat" + struct.pack(">Q", len(data) + 16) if long_mdat else u32(len(data) + 8) + b"mdat") + data
    head = 16 if long_mdat else 8
    if front:
        return ftyp + index(len(ftyp) + len(index(0)) + head) + mdat
    return ftyp + mdat + index(len(ftyp) + head)


def frames_of(n, seed=0, w=8, h=8, size=None):
    """n Hap frames that all differ (not compressed; of different lengths through a longer header)."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        raw = rng.randbytes(hap.dxt_size(w, h, "hap"))
        out.append(len(raw).to_bytes(3, "little") + b"\xAB" + raw if i % 3 or size else bytes(3) + b"\xAB" + len(raw).to_bytes(4, "little") + raw)
    return out


def by_av(path):
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        cc = s.codec_context
        return dict(codec=cc.name, size=(cc.width, cc.height), declared=int(s.frames or 0), rate=s.average_rate, packets=[bytes(p) for p in c.demux(s) if p.size])


def by_us(path):
    m = Movie(path)
    return dict(codec=m.codec, size=(m.width, m.height), declared=m.declared, rate=m.rate, packets=list(m.packets()))


LAYOUTS = {
    "plain": {}, "index first": dict(front=True), "64 bit offsets": dict(co64=True), "64 bit data box": dict(long_mdat=True), "one chunk": dict(per_chunk=(99,)),
    "uneven chunks": dict(per_chunk=(3, 1, 1, 4, 2)), "gaps": dict(per_chunk=(2,), gap=37), "all one size": dict(same=True), "8 bit sizes": dict(stz=8), "16 bit sizes": dict(stz=16),
    "sound first": dict(audio_first=True), "free boxes": dict(extra=(box(b"free", bytes(50)), box(b"wide"))), "29.97": dict(scale=30000, steps=[(13, 1001)]),
    "uneven steps": dict(steps=[(5, 100), (4, 150), (4, 50)]), "Hap Q name": dict(fourcc=b"HapY"), "whole edit": dict(edits=[(0, 325)]),
    "empty edit first": dict(edits=[(-1, 150), (0, 325)]), "cut at the start": dict(edits=[(300, 250)]), "cut inside a frame": dict(edits=[(350, 200)]),
    "cut at the end": dict(edits=[(0, 100)]), "both ends, 64 bit": dict(edits=[(250, 130)], wide_edits=True), "two edits": dict(edits=[(800, 75), (0, 100)]),
    "played twice": dict(edits=[(0, 325), (0, 325)]), "edit past the end": dict(edits=[(0, 9000)]), "edit starts past the end": dict(edits=[(5000, 100)]),
    "edits and uneven steps": dict(edits=[(420, 180)], steps=[(5, 100), (4, 150), (4, 50)]), "odd scales": dict(edits=[(77, 401)], movie_scale=1000, scale=90000, steps=[(13, 3003)]),
}


@pytest.mark.parametrize("name", LAYOUTS)
def test_every_layout_gives_what_ffmpeg_gives(tmp_path, name):
    kw = LAYOUTS[name]
    p = tmp_path / "x.mov"
    p.write_bytes(movie(frames_of(13, size=kw.get("same")), **kw))
    assert by_us(p) == by_av(p)


def test_random_edits_and_steps_give_what_ffmpeg_gives(tmp_path):
    rng = random.Random(5)
    p = tmp_path / "x.mov"
    for _ in range(300):
        n = rng.randint(1, 20)
        steps, left = [], n
        while left:
            k = rng.randint(1, left)
            steps.append((k, rng.randint(1, 300)))
            left -= k
        total = sum(a * b for a, b in steps)
        edits = [(rng.choice([-1, 0, rng.randint(0, total + 50)]) if i == 0 else rng.randint(0, total), rng.randint(1, total + 200)) for i in range(rng.randint(0, 3))]
        kw = dict(steps=steps, edits=edits or None, per_chunk=[rng.randint(1, 5) for _ in range(3)], movie_scale=rng.choice([600, 1000, 2400, 90000]), front=rng.random() < 0.5)
        p.write_bytes(movie(frames_of(n, seed=n), **kw))
        assert by_us(p) == by_av(p), kw


def test_starting_later_reads_the_same_frames(tmp_path):
    p = tmp_path / "x.mov"
    p.write_bytes(movie(frames_of(13), per_chunk=(4,)))
    r = hap.open_hap(p)
    every = list(r.iter_frames())
    assert len(every) == 13
    for start in (1, 5, 12, 13, 50):
        assert list(r.iter_frames(start)) == every[start:]


@pytest.mark.parametrize("make,word", [
    (lambda d: d[:len(d) // 2], "cut off"), (lambda d: b"", "not a QuickTime"), (lambda d: b"RIFF" + d, "not a QuickTime"),
    (lambda d: d.replace(b"moov", b"moof"), "fragmented"), (lambda d: d.replace(b"stco", b"stcx"), "offsets"), (lambda d: d.replace(b"stsz", b"stsx"), "sizes")])
def test_what_it_cannot_read_is_said(tmp_path, make, word):
    p = tmp_path / "x.mov"
    p.write_bytes(make(movie(frames_of(5))))
    with pytest.raises(ValueError, match=word):
        hap.open_hap(p)


FF = lk_encode.find_ffmpeg()


@pytest.mark.skipif(not FF.path, reason="needs ffmpeg")
@pytest.mark.parametrize("kind", ["fragmented", "compressed"])
def test_a_refused_file_plays_after_the_conversion_the_message_names(tmp_path, kind):
    good, odd, new = tmp_path / "good.mov", tmp_path / "old.mov", tmp_path / "new.mov"
    good.write_bytes(movie(frames_of(13)))
    if kind == "fragmented":
        subprocess.run([FF.path, "-v", "error", "-i", str(good), "-c", "copy", "-movflags", "+frag_keyframe+empty_moov", str(odd)], check=True)
    else:
        whole = good.read_bytes()
        at = whole.index(b"moov") - 4                                      # the index is the last box
        odd.write_bytes(whole[:at] + box(b"moov", box(b"cmov", box(b"dcom", b"zlib"), box(b"cmvd", u32(len(whole) - at), zlib.compress(whole[at:])))))
    assert by_av(odd)["packets"] == by_us(good)["packets"]                  # FFmpeg reads it: it is a sound file
    with pytest.raises(ValueError, match=kind) as refused:
        hap.open_hap(odd)
    words = str(refused.value).split("convert it once: ")[1].rstrip(")").split()
    assert words[0] == "ffmpeg"
    subprocess.run([FF.path, *words[1:]], cwd=tmp_path, check=True, capture_output=True)
    assert by_us(new)["packets"] == by_us(good)["packets"] and len(list(hap.open_hap(new).iter_frames())) == 13
    for page in ("README.md", "docs/TROUBLESHOOTING.md"):
        assert " ".join(words) in (Path(__file__).resolve().parents[2] / page).read_text("utf-8")


def test_a_file_cut_off_in_the_pictures_never_gives_a_wrong_frame(tmp_path):
    p = tmp_path / "x.mov"
    whole = movie(frames_of(6), front=True)
    p.write_bytes(whole)
    good = list(hap.open_hap(p).iter_frames())
    p.write_bytes(whole[:-60])
    got = []
    with pytest.raises(ValueError):
        for f in hap.open_hap(p).iter_frames():
            got.append(f)
    assert got == good[:len(got)] and len(got) == 4


def test_damaged_files_raise_valueerror_and_nothing_else(tmp_path):
    rng = random.Random(3)
    p = tmp_path / "x.mov"
    base = [movie(frames_of(6), **LAYOUTS[k]) for k in ("plain", "two edits", "64 bit offsets", "16 bit sizes")]
    for _ in range(1500):
        b = bytearray(rng.choice(base))
        at = b.index(b"moov") - 4
        for _ in range(rng.randint(1, 4)):
            b[rng.randrange(at, len(b))] = rng.choice([0, 1, 255, rng.randrange(256)])
        p.write_bytes(b)
        try:
            for i, f in enumerate(hap.open_hap(p).iter_frames()):
                if i > 50:
                    break
        except ValueError:
            pass


@pytest.mark.skipif(not os.environ.get("MOV_CORPUS"), reason="MOV_CORPUS names a folder of real clips")
def test_a_whole_library_reads_the_same_with_both():
    kinds, n = {}, 0
    for p in sorted(Path(os.environ["MOV_CORPUS"]).rglob("*.mov")):
        m, digest, count = Movie(p), hashlib.sha256(), 0
        with av.open(str(p)) as c:
            s = c.streams.video[0]
            assert (m.codec, m.width, m.height, m.declared, m.rate) == (s.codec_context.name, s.codec_context.width, s.codec_context.height, s.frames, s.average_rate), p
            theirs = (bytes(k) for k in c.demux(s) if k.size)
            for ours in m.packets():
                assert ours == next(theirs), (p, count)
                digest.update(ours)
                count += 1
            assert next(theirs, None) is None and count == m.declared, p
        r = hap.open_hap(p)
        kinds.setdefault(r.texture_format, []).append(count)
        n += count
    print("\n" + "\n".join(f"{k}: {len(v)} files, {sum(v)} frames" for k, v in sorted(kinds.items())))
    assert n


def test_the_rate_is_exact(tmp_path):
    p = tmp_path / "x.mov"
    p.write_bytes(movie(frames_of(13), scale=30000, steps=[(13, 1001)]))
    assert hap.open_hap(p).fps == Fraction(30000, 1001)
