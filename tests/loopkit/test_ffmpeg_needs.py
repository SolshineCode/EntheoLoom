"""The setup file brings an ffmpeg of its own, built with only what the program asks for (installer/windows/ffmpeg/build.sh).
This reads the program's own ffmpeg commands and fails when one names an encoder, format or filter that build lacks."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = (ROOT / "installer" / "windows" / "ffmpeg" / "build.sh").read_text(encoding="utf-8")
SHIPPED = ("stage", "loopkit", "studio", "entheoloom")
FORMAT_OF = {"s16le": "pcm_s16le", "f32le": "pcm_f32le"}


def enabled(kind):
    return set(",".join(re.findall(rf"--enable-{kind}=([\w,]+)", BUILD)).split(","))


def sources():
    for folder in SHIPPED:
        for p in sorted((ROOT / folder).rglob("*.py")):
            yield p.relative_to(ROOT).as_posix(), p.read_text(encoding="utf-8")


def named(pattern):
    return {(m, where) for where, text in sources() for m in re.findall(pattern, text)}


def test_every_encoder_a_command_names_is_in_the_build():
    used = named(r'"-c:[va]",\s*"(\w+)"')
    assert len(used) >= 7
    assert [u for u in used if u[0] != "copy" and u[0] not in enabled("encoder")] == []


def test_every_format_a_command_names_is_in_the_build():
    used = named(r'"-(?:f|segment_format)",\s*"(\w+)"')
    have = enabled("muxer") | enabled("indev") | {"concat"}                # concat is only read; every reader is in
    assert len(used) >= 8
    assert [u for u in used if FORMAT_OF.get(u[0], u[0]) not in have] == []


def test_every_filter_a_command_names_is_in_the_build():
    chains = named(r'"-[va]f",\s*f?"([^"]+)"') | named(r'f?"((?:format|scale|trim|setpts|select|premultiply|vflip|color)=?[^"\s]*[=,][^"]*)"')
    used = {(re.split(r"=", part, maxsplit=1)[0], where) for chain, where in chains for part in re.split(r"(?<!\\),", chain)}
    used = {(f, w) for f, w in used if re.fullmatch(r"[a-z]+", f)}
    assert {"scale", "format", "trim", "setpts", "vflip", "premultiply", "apad"} <= {f for f, _ in used}
    assert [u for u in used if u[0] not in enabled("filter")] == []


def test_transparent_webm_readers_are_in_the_build():
    assert "libvpx-vp9" in (ROOT / "loopkit" / "ingest_media.py").read_text(encoding="utf-8") and "--enable-libvpx " in BUILD
    assert "--disable-decoders" not in BUILD and "--disable-demuxers" not in BUILD
