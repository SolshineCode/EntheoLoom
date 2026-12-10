"""Video cut-outs: a library clip becomes a Hap Alpha clip of its subject. Fake models here (no GPU)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import cutout as co  # noqa: E402
from loopkit import cutout_video as cv  # noqa: E402
from loopkit import encode as enc  # noqa: E402
from loopkit import library as lib  # noqa: E402
from loopkit import sidecar as sc  # noqa: E402

INFO = enc.find_ffmpeg()
FF = INFO.path
needs_hap = pytest.mark.skipif(not INFO.hap, reason="no ffmpeg with a HAP encoder")
NOWIN = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}


def test_mask_iou():
    a = np.zeros((10, 10), np.float32)
    a[:5] = 1
    b = np.zeros((10, 10), np.float32)
    b[:, :5] = 1
    assert cv.mask_iou(a, a) == 1.0
    assert cv.mask_iou(a, b) == pytest.approx(25 / 75)
    assert cv.mask_iou(np.zeros((3, 3)), np.zeros((3, 3))) == 1.0


class FakeFirst:
    """First-frame subject finder: alpha = bright pixels."""
    name, version, size = "fake", "0", 64

    def predict(self, sq):
        return (sq.mean(2) > 128).astype(np.float32)

    def close(self):
        pass


class FakeTracker:
    """Tracks by brightness on every frame (stands in for SAM 2 video propagation)."""
    name, version = "fake-tracker", "0"

    def __init__(self):
        self.first = None

    def track(self, frames, first_masks):
        self.first = first_masks
        return [(f.mean(2) > 128).astype(np.float32) for f in frames]

    def close(self):
        pass


def make_clip(root, slug, frames=6, size=(96, 64)):
    paths = lib.clip_paths(root, slug)
    paths.dir.mkdir(parents=True)
    w, h = size
    with enc.LoopWriter(FF, paths.video, size, 24, "hap", frames) as wr:
        for t in range(frames):
            f = np.full((h, w, 3), 30, np.uint8)
            f[16:48, 10 + 6 * t:40 + 6 * t] = 230
            wr.write(f)
    sc.save(paths.sidecar, sc.new_sidecar(video=paths.video_name, width=w, height=h, fps=24, frames=frames, beats=2,
                                          codec="hap", tags=["veo"], cue_points=[{"name": "drop", "beat": 1}]))
    return paths


@needs_hap
def test_cutout_clip_writes_hap_alpha_loop(tmp_path):
    make_clip(tmp_path, "src")
    tracker = FakeTracker()
    res = cv.cutout_clip(tmp_path, "src", matting=co.Matting(model=FakeFirst()), tracker=tracker)
    d = res.sidecar
    assert res.slug == "src-cutout" and d["codec"] == "hap_alpha" and d["alpha"] == "channel"
    assert d["frames"] == 6 and d["beats"] == 2 and d["fps"] == {"num": 24, "den": 1}
    assert d["cue_points"] == [{"name": "drop", "beat": 1}]
    assert "cutout" in d["tags"] and "veo" in d["tags"]
    cut = d["provenance"]["cutout"]
    assert cut["tracker"] == "fake-tracker" and cut["frames"] == 6 and "seam_iou" in cut
    assert len(tracker.first) == 1 and tracker.first[0].shape == (64, 96)
    r = subprocess.run([FF, "-loglevel", "error", "-i", str(res.dir / d["video"]), "-f", "rawvideo", "-pix_fmt", "rgba",
                        "-"], capture_output=True, **NOWIN)
    v = np.frombuffer(r.stdout, np.uint8).reshape(6, 64, 96, 4)
    assert v[0, 32, 25, 3] > 200 and v[0, 5, 90, 3] < 30
    assert v[5, 32, 25 + 30, 3] > 200                      # the subject was followed to frame 5
    scan = lib.scan(tmp_path)
    assert scan.errors == [] and sorted(c.slug for c in scan.clips) == ["src", "src-cutout"]


@needs_hap
def test_cutout_clip_refuses_existing_alpha_without_force(tmp_path):
    p = make_clip(tmp_path, "a", frames=3)
    d = sc.load(p.sidecar)
    d["alpha"] = "channel"
    sc.save(p.sidecar, d)
    with pytest.raises(ValueError, match="force"):
        cv.cutout_clip(tmp_path, "a", matting=co.Matting(model=FakeFirst()), tracker=FakeTracker())


@needs_hap
def test_a_cutout_keeps_where_its_source_came_from(tmp_path):
    p = make_clip(tmp_path, "src", frames=3)
    sc.save(p.sidecar, sc.set_origin(sc.load(p.sidecar), "owned", credit="my camera"))
    d = cv.cutout_clip(tmp_path, "src", matting=co.Matting(model=FakeFirst()), tracker=FakeTracker()).sidecar
    assert d["provenance"]["origin"] == "owned" and d["provenance"]["credit"] == "my camera"
    assert "owned" in d["tags"]
