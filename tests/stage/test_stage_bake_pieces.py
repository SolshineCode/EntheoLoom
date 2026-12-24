"""A long scene drawn in pieces (stage.bake.runner.render_scene): what is done is kept, and the pictures are the same. No graphics card."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("cv2")
from stage.bake import harvest as H, runner  # noqa: E402
from stage.bake.scene import Scene  # noqa: E402


@pytest.mark.parametrize("name", ["blocks-corner", "bricks-plain"])
def test_pieces(name, tmp_path, monkeypatch):
    from dataclasses import replace
    drawn = []

    def frames(self, size, fps, models_dir=None, over=0, every=1, ctx=None, start=0):
        for i in range(start, self.count(fps)):
            drawn.append(i)
            yield np.full((size[1], size[0], 4), (i % 250, 3, 7, 200), np.uint8)
    monkeypatch.setattr(Scene, "frames", frames)
    rec = replace(H.recipes(name, "small")[0][1], size=(16, 8), beats=4)
    n, got, turns = rec.frames(), None, 0
    while got is None:
        turns += 1
        try:
            got = list(runner.render_scene(tmp_path, keep=tmp_path / "keep", seconds=0 if turns < 4 else None)(rec, rec.size, rec.fps, n))
        except runner.Unfinished:
            pass
    assert turns == 4 and drawn == list(range(n)) and len(got) == n
    assert got[5].shape == (8, 16, 4 if rec.alpha else 3) and tuple(got[5][0, 0]) == ((5, 3, 7, 200) if rec.alpha else (5, 3, 7))
    assert not list((tmp_path / "keep").iterdir())


def test_a_film_is_not_begun_when_little_of_the_time_is_left(tmp_path, monkeypatch):
    from dataclasses import replace
    monkeypatch.setattr(Scene, "frames", lambda self, size, fps, models_dir=None, start=0, **kw: (np.zeros((size[1], size[0], 4), np.uint8) for _ in range(start, self.count(fps))))
    now = [0.0]
    monkeypatch.setattr(runner.time, "monotonic", lambda: now.__setitem__(0, now[0] + 1.0) or now[0])
    rec = replace(H.recipes("bricks-plain", "small")[0][1], size=(16, 8), beats=4)
    n = rec.frames()
    with pytest.raises(runner.Unfinished, match="not packed yet"):
        list(runner.render_scene(tmp_path, keep=tmp_path / "keep", seconds=n + 5)(rec, rec.size, rec.fps, n))
    assert len(list(runner.render_scene(tmp_path, keep=tmp_path / "keep", seconds=n + 5)(rec, rec.size, rec.fps, n))) == n


def test_a_picture_is_kept_in_one_go(tmp_path, monkeypatch):
    """np.save writes a view that leaves out a channel in tiny bits: 0.37 s a picture of 1920 x 1080 instead of 0.005."""
    from dataclasses import replace
    monkeypatch.setattr(Scene, "frames", lambda self, size, fps, models_dir=None, start=0, **kw: (np.zeros((size[1], size[0], 4), np.uint8) for _ in range(start, self.count(fps))))
    whole, save = [], np.save
    monkeypatch.setattr(np, "save", lambda at, a: (whole.append(a.flags.c_contiguous), save(at, a)))
    rec = replace(H.recipes("blocks-corner", "small")[0][1], size=(16, 8), beats=4, alpha=False)
    list(runner.render_scene(tmp_path, keep=tmp_path / "keep")(rec, rec.size, rec.fps, rec.frames()))
    assert len(whole) == rec.frames() and all(whole)


def test_a_picture_without_alpha_is_whole_and_has_the_same_colours():
    f = np.random.default_rng(3).integers(0, 256, (6, 5, 4), np.uint8)
    got = runner._without_alpha(f)
    assert got.flags.c_contiguous and np.array_equal(got, f[..., :3])
