"""loopkit.from_recording: N beats of an engine recording at any tempo become one library loop (real ffmpeg)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import encode as enc  # noqa: E402
from loopkit import from_recording as fr  # noqa: E402
from loopkit import library as lib  # noqa: E402

FFMPEG = enc.find_ffmpeg().path
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="no ffmpeg")


@pytest.fixture
def recording(tmp_path):
    out = tmp_path / "rec" / "take1.mp4"
    out.parent.mkdir()
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=320x180:rate=30:duration=8", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)],
                   check=True, timeout=60)
    return out


def leftovers(root):
    c = Path(root) / "clips"
    return sorted(p.name for p in c.iterdir()) if c.exists() else []


def test_128_bpm_8_beats_from_one_second(recording, tmp_path):
    root = tmp_path / "lib"
    clip = fr.loop_from_recording(recording, root, bpm=128, beats=8, start_s=1.0, codec="h264_intra",
                                  extra_provenance={"scene": "kene", "params": {"zoom": 1.25}})
    d = clip.sidecar
    assert d["frames"] == 113 and d["beats"] == 8 and d["fps"] == {"num": 30, "den": 1}
    assert d["bpm"] == pytest.approx(8 * 60 * 30 / 113, abs=1e-5)
    assert d["loop_closure"] in ("crossfade", "exact")
    p = d["provenance"]
    assert p["program"] == "loopkit.from_recording" and p["source_name"] == "take1.mp4"
    assert p["extra"] == {"scene": "kene", "params": {"zoom": 1.25}}
    assert "bpm=128" in p["closure_detail"] and "nearest" in p["closure_detail"] and "start frame 30" in p["closure_detail"]
    assert "engine" in d["tags"]
    res = lib.scan(root)
    assert res.errors == [] and res.warnings == [] and len(res.clips) == 1


def test_174_bpm_gives_83_frames(recording, tmp_path):
    clip = fr.loop_from_recording(recording, tmp_path / "lib", bpm=174, beats=8, codec="h264_intra")
    assert clip.sidecar["frames"] == 83


def test_too_short_recording_names_missing_seconds_and_writes_nothing(recording, tmp_path):
    root = tmp_path / "lib"
    # start 180 + 113 + 14 overlap = 307 frames, the recording has 240: 67 frames = 2.23 s missing
    with pytest.raises(ValueError, match=r"2\.23 s"):
        fr.loop_from_recording(recording, root, bpm=128, beats=8, start_s=6.0, codec="h264_intra")
    assert leftovers(root) == []


def test_oversized_extra_provenance_is_dropped_with_a_note(recording, tmp_path):
    clip = fr.loop_from_recording(recording, tmp_path / "lib", bpm=128, beats=4, codec="h264_intra",
                                  extra_provenance={"blob": "x" * 40000})
    p = clip.sidecar["provenance"]
    assert "extra" not in p and "extra_provenance dropped" in p["closure_detail"]


def test_non_json_values_are_dropped_per_key(recording, tmp_path):
    clip = fr.loop_from_recording(recording, tmp_path / "lib", bpm=128, beats=4, codec="h264_intra",
                                  extra_provenance={"ok": 1, "bad": {1, 2}, "nan": float("nan")})
    assert clip.sidecar["provenance"]["extra"] == {"ok": 1}


def test_cli(recording, tmp_path, capsys):
    root = tmp_path / "lib"
    rc = fr.main([str(recording), "--library", str(root), "--bpm", "128", "--beats", "4", "--start", "0.5",
                  "--name", "stage take", "--tag", "live", "--codec", "h264_intra"])
    assert rc == 0
    line = capsys.readouterr().out.strip()
    assert line.startswith("stage-take-4b") and "frames=56" in line and "seam_after=" in line
    assert "live" in lib.scan(root).clips[0].data["tags"]
    assert fr.main([str(recording), "--library", str(root), "--bpm", "128", "--beats", "8", "--start", "7"]) == 1
