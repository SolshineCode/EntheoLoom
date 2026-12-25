"""stage.filecheck: does a clip flash too much, has a recording holes in its sound? Made-up files; ffmpeg only, no network, no model."""
import shutil
import subprocess
import wave

import numpy as np
import pytest

pytest.importorskip("cv2")
from stage import filecheck as F  # noqa: E402

try:
    FF = F.ffmpeg()
except Exception:  # noqa: BLE001
    FF = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(not FF, reason="needs ffmpeg")


def video(path, frames, fps=30, codec=("-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12")):
    h, w = frames[0].shape[:2]
    pix = "rgba" if frames[0].shape[2] == 4 else "rgb24"
    subprocess.run([FF, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", *codec, str(path)], input=b"".join(f.tobytes() for f in frames), check=True)
    return path


def grey(v):
    return np.full((90, 160, 3), v, np.uint8)


def test_a_strobe_is_found_with_its_second_and_a_slow_fade_is_fine(tmp_path):
    calm = [grey(60)] * 60
    strobe = [grey(230 if (i // 4) % 2 else 20) for i in range(60)]
    d = F.flicker(video(tmp_path / "s.mp4", calm + strobe))
    assert d["state"] == "stop" and d["swings"] > 4 and 1.5 <= d["when"] <= 3.0 and "0:0" in d["words"], d
    five = F.flicker(video(tmp_path / "5.mp4", [grey(230 if (i // 3) % 2 else 20) for i in range(90)]))
    assert five["state"] == "stop" and five["flashes"] >= 5 and five["swings"] >= 10 and "more than three" in five["words"], ("exactly as fast as the swings' step", five)
    slow = F.flicker(video(tmp_path / "f.mp4", [grey(int(127 + 100 * np.sin(i / 60 * np.pi))) for i in range(120)]))
    assert slow["state"] == "good" and slow["swings"] <= 3 and "does not make it safe for everyone" in slow["words"], slow


def test_a_clip_with_transparency_is_measured_too(tmp_path):
    f = []
    for i in range(60):
        a = np.zeros((90, 160, 4), np.uint8)
        a[..., :3] = 255
        a[..., 3] = 255 if (i // 3) % 2 else 0
        f.append(a)
    d = F.flicker(video(tmp_path / "a.mov", f, codec=("-c:v", "qtrle", "-pix_fmt", "argb")))
    assert d["state"] == "stop", d


def test_a_file_that_is_no_video_says_so(tmp_path):
    (tmp_path / "x.mp4").write_text("no")
    for f in (F.flicker, F.sound):
        with pytest.raises(ValueError, match="could not be read|no sound"):
            f(tmp_path / "x.mp4")
    with pytest.raises(ValueError, match="no such file"):
        F.flicker(tmp_path / "gone.mp4")


def sound(path, holes=(), seconds=6, rate=48000, level=0.3):
    t = np.arange(int(seconds * rate)) / rate
    x = level * np.sin(2 * np.pi * 220 * t) + 0.02 * np.random.default_rng(0).normal(0, 1, len(t))
    for at, long in holes:
        x[int(at * rate):int((at + long) * rate)] = 0.0
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", ""))
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def test_holes_in_the_sound_are_found_with_their_times(tmp_path):
    d = F.sound(sound(tmp_path / "h.wav", [(1.5, 0.010), (4.0, 0.120)]))
    assert d["state"] == "stop" and [round(h["at"], 1) for h in d["holes"]] == [1.5, 4.0], d
    assert d["holes"][1]["ms"] == pytest.approx(120, abs=6) and d["holes"][0]["ms"] == pytest.approx(10, abs=4)


def test_whole_sound_and_a_quiet_end_are_no_holes(tmp_path):
    assert F.sound(sound(tmp_path / "w.wav"))["state"] == "good"
    long_pause = F.sound(sound(tmp_path / "p.wav", [(2.0, 2.5)]))
    assert long_pause["state"] == "good" and not long_pause["holes"], "a break in the music is no hole"
    d = F.sound(sound(tmp_path / "n.wav", [(0.0, 6.0)]))
    assert d["state"] == "stop" and "silent" in d["words"]


def test_it_can_be_stopped(tmp_path):
    f = video(tmp_path / "l.mp4", [grey(60)] * 300)
    with pytest.raises(F.Stopped):
        F.flicker(f, stopped=lambda: True)
