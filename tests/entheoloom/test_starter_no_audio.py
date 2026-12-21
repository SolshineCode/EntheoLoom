"""`entheoloom starter` never puts a clip with a sound track into the library: library clips carry no audio."""
import io
import struct
import subprocess
import zipfile

import pytest

from entheoloom import starter as st
from loopkit import encode as lk_enc
from test_starter import Site


def box(kind, payload=b""):
    return struct.pack(">I", 8 + len(payload)) + kind + payload


def hdlr(handler):
    return box(b"hdlr", b"\0\0\0\0" + b"\0\0\0\0" + handler + b"\0" * 12 + b"\0")


def trak(handler):
    return box(b"trak", box(b"tkhd", b"\0" * 84) + box(b"mdia", box(b"mdhd", b"\0" * 24) + hdlr(handler)))


def movie(*handlers, large_mdat=False):
    """A minimal MP4/MOV box tree: ftyp, mdat, then moov with one trak per handler (vide, soun, ...)."""
    mdat = (struct.pack(">I", 1) + b"mdat" + struct.pack(">Q", 16 + 4) + b"data") if large_mdat else box(b"mdat", b"x" * 32)
    return box(b"ftyp", b"qt  \0\0\0\0qt  ") + mdat + box(b"moov", box(b"mvhd", b"\0" * 100)
                                                         + b"".join(trak(h) for h in handlers))


def clip_zip(slug, video_bytes, ext=".mov"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"{slug}/{slug}{ext}", video_bytes)
        z.writestr(f"{slug}/{slug}.loop.json", "{}")
    return buf.getvalue()


@pytest.fixture
def site():
    s = Site()
    yield s
    s.close()


def test_the_box_reader_finds_a_sound_track():
    assert st.has_sound_track_bytes(movie(b"vide", b"soun"))
    assert st.has_sound_track_bytes(movie(b"soun", large_mdat=True))
    assert not st.has_sound_track_bytes(movie(b"vide"))
    assert not st.has_sound_track_bytes(movie(b"vide", large_mdat=True))
    assert not st.has_sound_track_bytes(b"video-bytes")              # not a box tree: nothing to find
    assert not st.has_sound_track_bytes(b"")


def test_a_clip_with_a_sound_track_is_refused_and_the_rest_install(site, tmp_path):
    url = site.add_pack({"loud-8b": clip_zip("loud-8b", movie(b"vide", b"soun")),
                         "quiet-8b": clip_zip("quiet-8b", movie(b"vide"))})
    lib = tmp_path / "library"
    res = st.install(url, lib)
    assert res.installed == ["quiet-8b"]
    assert [f[0] for f in res.failed] == ["loud-8b"] and "sound" in res.failed[0][1]
    assert not (lib / "clips" / "loud-8b").exists()
    assert (lib / "clips" / "quiet-8b" / "quiet-8b.mov").is_file()


FFMPEG = lk_enc.find_ffmpeg().path


@pytest.mark.skipif(FFMPEG is None, reason="no ffmpeg")
@pytest.mark.parametrize("ext,vcodec", [(".mp4", ["-c:v", "libx264", "-pix_fmt", "yuv420p"]),
                                        (".mov", ["-c:v", "libx264", "-pix_fmt", "yuv420p"])])
def test_a_real_video_with_sound_is_refused(site, tmp_path, ext, vcodec):
    loud, quiet = tmp_path / f"loud{ext}", tmp_path / f"quiet{ext}"
    base = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=64x48:r=10:d=1"]
    assert subprocess.run(base + ["-f", "lavfi", "-i", "sine=duration=1"] + vcodec + ["-c:a", "aac", "-shortest",
                                                                                     str(loud)]).returncode == 0
    assert subprocess.run(base + vcodec + [str(quiet)]).returncode == 0
    url = site.add_pack({"loud-8b": clip_zip("loud-8b", loud.read_bytes(), ext),
                         "quiet-8b": clip_zip("quiet-8b", quiet.read_bytes(), ext)})
    res = st.install(url, tmp_path / "library")
    assert res.installed == ["quiet-8b"] and [f[0] for f in res.failed] == ["loud-8b"]
