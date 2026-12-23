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
