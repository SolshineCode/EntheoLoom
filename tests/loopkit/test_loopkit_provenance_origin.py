"""Where a clip came from: provenance.origin (made | owned | external, absent = unknown) and provenance.credit, plus the
matching tag. Written by ingest (--origin, --credit), kept by sidecar validation, changed later by sidecar.set_origin."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import encode as enc  # noqa: E402
from loopkit import ingest as ing  # noqa: E402
from loopkit import library as lib  # noqa: E402
from loopkit import sidecar as sc  # noqa: E402

INFO = enc.find_ffmpeg()
FF = INFO.path
needs_ff = pytest.mark.skipif(not FF, reason="no ffmpeg")
needs_hap = pytest.mark.skipif(not (FF and INFO.hap), reason="no ffmpeg with a HAP encoder")
NOWIN = dict(creationflags=0x08000000) if sys.platform == "win32" else {}


def base(**prov):
    return sc.new_sidecar(video="a.mov", width=64, height=48, fps=25, frames=10, beats=4, codec="hap",
                          tags=["ingest", "imported"], provenance=prov)


# ---------------------------------------------------------------- the sidecar fields

def test_origin_and_credit_survive_validation():
    d = base(program="loopkit.ingest", origin="owned", credit="Shot by me, 2026")
    assert d["provenance"]["origin"] == "owned" and d["provenance"]["credit"] == "Shot by me, 2026"
    assert sc.validate(d) == d


def test_an_old_clip_has_no_origin_keys_at_all():
    d = base(program="loopkit.ingest")
    assert "origin" not in d["provenance"] and "credit" not in d["provenance"]
    assert sc.origin_of(d) is None


@pytest.mark.parametrize("bad", ["stolen", "MADE", "", 3, None, ["made"]])
def test_an_unknown_origin_is_dropped_not_fatal(bad):
    d = base(program="x", origin=bad)
    assert "origin" not in d["provenance"]


def test_credit_is_cleaned_and_capped():
    assert sc.clean_credit("  https://example.org/a  ") == "https://example.org/a"
    assert sc.clean_credit("a\tb\nc\x00d") == "a b c d"
    assert len(sc.clean_credit("x" * 1000)) == sc.MAX_CREDIT
    assert sc.clean_credit(None) == "" and sc.clean_credit("   ") == ""
    d = base(program="x", credit="x" * 1000)
    assert len(d["provenance"]["credit"]) == sc.MAX_CREDIT
    assert "credit" not in base(program="x", credit=" \n ")["provenance"]
    assert "credit" not in base(program="x", credit=12)["provenance"]


def test_set_origin_sets_the_field_and_exactly_one_origin_tag():
    d = base(program="loopkit.ingest", origin="external", credit="old")
    d["tags"] = d["tags"] + ["external"]
    out = sc.set_origin(d, "owned")
    assert out["provenance"]["origin"] == "owned" and out["provenance"]["credit"] == "old"   # credit kept
    assert "owned" in out["tags"] and "external" not in out["tags"] and "imported" in out["tags"]
    assert d["provenance"]["origin"] == "external"                                          # input not changed
    out2 = sc.set_origin(out, "made", credit="  new one ")
    assert out2["provenance"]["credit"] == "new one" and out2["tags"].count("made") == 1
    assert "credit" not in sc.set_origin(out2, "made", credit="")["provenance"]             # "" clears it
    with pytest.raises(ValueError, match="origin"):
        sc.set_origin(d, "borrowed")


def test_origin_tags_are_the_origin_names():
    assert sc.ORIGINS == ("made", "owned", "external")


# ---------------------------------------------------------------- ingest

def make_mp4(path, frames=60, rate=25):
    r = subprocess.run([FF, "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=size=64x48:rate={rate}",
                        "-frames:v", str(frames), "-pix_fmt", "yuv420p", str(path)], capture_output=True, **NOWIN)
    assert r.returncode == 0, r.stderr
    return path


@needs_ff
def test_ingest_writes_origin_credit_and_tag_on_a_video(tmp_path):
    src = make_mp4(tmp_path / "v.mp4")
    made = ing.ingest(src, tmp_path / "lib", bpm=120, beat_lengths=(2,), max_clips=1, origin="external",
                      credit="https://example.org/clip")
    p = made[0].sidecar["provenance"]
    assert p["origin"] == "external" and p["credit"] == "https://example.org/clip"
    assert "external" in made[0].sidecar["tags"]


@needs_ff
def test_ingest_without_origin_leaves_it_unknown(tmp_path):
    src = make_mp4(tmp_path / "v.mp4")
    made = ing.ingest(src, tmp_path / "lib", bpm=120, beat_lengths=(2,), max_clips=1)
    assert "origin" not in made[0].sidecar["provenance"]
    assert not set(sc.ORIGINS) & set(made[0].sidecar["tags"])


@needs_ff
def test_ingest_refuses_an_unknown_origin_before_writing_anything(tmp_path):
    src = make_mp4(tmp_path / "v.mp4")
    with pytest.raises(ValueError, match="origin"):
        ing.ingest(src, tmp_path / "lib", bpm=120, beat_lengths=(2,), origin="stolen")
    assert not (tmp_path / "lib" / "clips").exists() or lib.scan(tmp_path / "lib").clips == []


@needs_hap
def test_ingest_image_writes_origin_too(tmp_path):
    from PIL import Image
    p = tmp_path / "pic.png"
    Image.new("RGBA", (40, 40), (200, 10, 10, 255)).save(p)
    made = ing.ingest(p, tmp_path / "lib", origin="made", credit="me")
    sd = made[0].sidecar
    assert sd["provenance"]["origin"] == "made" and sd["provenance"]["credit"] == "me" and "made" in sd["tags"]


def test_the_command_line_refuses_a_bad_origin(capsys):
    with pytest.raises(SystemExit) as e:
        ing.main(["x.mp4", "--origin", "stolen"])
    assert e.value.code == 2 and "origin" in capsys.readouterr().err


@needs_ff
def test_the_command_line_passes_origin_and_credit(tmp_path):
    src = make_mp4(tmp_path / "v.mp4")
    assert ing.main([str(src), "--library", str(tmp_path / "lib"), "--beats", "2", "--max-clips", "1",
                     "--origin", "owned", "--credit", "Ada's camera"]) == 0
    clip = lib.scan(tmp_path / "lib").clips[0]
    assert clip.data["provenance"]["origin"] == "owned" and clip.data["provenance"]["credit"] == "Ada's camera"
