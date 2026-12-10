"""GIF ingest: a one-frame GIF is a still image, an animated GIF goes the video path, and a GIF too short for the asked
loop lengths keeps ONE loop of the longest length that fits. The GIFs are written by ffmpeg (no Pillow needed)."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import encode as enc  # noqa: E402
from loopkit import ingest as ing  # noqa: E402
from loopkit import library as lib  # noqa: E402
from loopkit import stills  # noqa: E402

INFO = enc.find_ffmpeg()
FF = INFO.path
pytestmark = pytest.mark.skipif(not FF, reason="no ffmpeg")
needs_hap = pytest.mark.skipif(not INFO.hap, reason="no ffmpeg with a HAP encoder")
NOWIN = dict(creationflags=0x08000000) if sys.platform == "win32" else {}


def make_gif(path, frames, rate=25, size="64x48"):
    """An animated test pattern GIF of exactly `frames` frames at `rate` fps (frames=1: a still GIF)."""
    r = subprocess.run([FF, "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={rate}",
                        "-frames:v", str(frames), "-loop", "0", str(path)], capture_output=True, **NOWIN)
    assert r.returncode == 0, r.stderr
    return path


def make_mp4(path, frames, rate=25):
    r = subprocess.run([FF, "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=size=64x48:rate={rate}",
                        "-frames:v", str(frames), "-pix_fmt", "yuv420p", str(path)], capture_output=True, **NOWIN)
    assert r.returncode == 0, r.stderr
    return path


def clips(root):
    return lib.scan(root).clips if (root / "clips").exists() else []


def test_gif_counts_as_an_image_extension_in_any_case():
    assert ".gif" in stills.IMAGE_EXTS
    assert stills.has_image_extension("a.gif") and stills.has_image_extension("A.GIF")


@needs_hap
def test_a_one_frame_gif_becomes_a_still_clip(tmp_path):
    gif = make_gif(tmp_path / "Star.GIF", 1)
    made = ing.ingest(gif, tmp_path / "lib", beat_lengths=(8,))
    assert len(made) == 1
    sc = made[0].sidecar
    assert sc["frames"] == 1 and sc["beats"] == 8 and "image" in sc["tags"]


def test_a_short_animated_gif_keeps_one_loop_of_the_longest_length_that_fits(tmp_path):
    gif = make_gif(tmp_path / "slide.gif", 48)                     # 1.92 s: 4 beats at 120 BPM (2 s) does not fit
    made = ing.ingest(gif, tmp_path / "lib", bpm=120, beat_lengths=(4, 8))
    assert len(made) == 1
    sc = made[0].sidecar
    assert sc["beats"] == 2 and sc["frames"] > 1 and "image" not in sc["tags"]
    assert len(clips(tmp_path / "lib")) == 1


def test_an_animated_gif_long_enough_is_cut_like_any_video(tmp_path):
    gif = make_gif(tmp_path / "long.gif", 125)                     # 5 s: 4 beats at 120 BPM fits exactly
    made = ing.ingest(gif, tmp_path / "lib", bpm=120, beat_lengths=(4,), max_clips=1)
    assert len(made) == 1 and made[0].sidecar["beats"] == 4 and made[0].sidecar["frames"] == 50


def test_the_fallback_never_picks_more_beats_than_were_asked(tmp_path):
    gif = make_gif(tmp_path / "slide.gif", 48)
    made = ing.ingest(gif, tmp_path / "lib", bpm=120, beat_lengths=(1,))
    assert [m.sidecar["beats"] for m in made] == [1]               # 1 beat = 12.5 frames: only nearest rounding makes it


def test_a_gif_too_short_for_even_one_beat_is_refused_and_leaves_the_library_alone(tmp_path):
    gif = make_gif(tmp_path / "blip.gif", 3)
    with pytest.raises(ValueError, match="no usable loop"):
        ing.ingest(gif, tmp_path / "lib", bpm=120, beat_lengths=(4,))
    assert clips(tmp_path / "lib") == []


def test_the_fallback_is_for_gifs_only_a_short_video_is_still_refused(tmp_path):
    mp4 = make_mp4(tmp_path / "short.mp4", 48)
    with pytest.raises(ValueError, match="no usable loop"):
        ing.ingest(mp4, tmp_path / "lib", bpm=120, beat_lengths=(4,))
    assert clips(tmp_path / "lib") == []
