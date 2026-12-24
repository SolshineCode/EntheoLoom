"""stage.rig.silhouettes.grounds: an edge that meets the picture's frame at a shallow angle does not break off and jump to the frame. Measured on the thin wedge between the two."""
import numpy as np
import pytest

pytest.importorskip("cv2")

from stage.rig import silhouettes as SL  # noqa: E402

W, H = 1200, 600


def scene(turn, thin=20):
    """A cloth before a wall in nearly the same plane. Its upper edge falls from 80 px at the left to the frame at x = 900; where the wall above it is thinner than `thin`
    it was taken for cloth, as in a real scan. (which, walls, g, light, the wall's true area above the cloth, the wedge that was taken for cloth)"""
    y, x = np.mgrid[0:H, 0:W]
    deep = 80 - 80 * x / 900.0 + 1.0 * np.sin(x / 40.0) * (x < 700)      # a cloth hangs a little wavy
    wall = y + 0.5 < deep
    which = np.where(wall, 0, 1)
    wedge = wall & (deep < thin)
    which[wedge] = 1
    light = np.where(wall, 180.0, 90.0) + np.random.default_rng(1).normal(0, 4, wall.shape)
    which, light, wall, wedge = (np.ascontiguousarray(turn(a)) for a in (which, light, wall, wedge))
    h, w = which.shape
    g = dict(cell=16, at=[], by=[], there=[np.zeros((h // 16, w // 16), bool)])
    walls = [dict(H=[], share=0.6), dict(H=[], share=0.4)]
    return which, walls, g, [light.astype(np.float32)] * 2, wall, wedge


@pytest.mark.parametrize("turn", [lambda a: a, lambda a: a[:, ::-1], lambda a: a[::-1], lambda a: a.T], ids=["top", "mirrored", "bottom", "side"])
@pytest.mark.parametrize("lit", [True, False], ids=["seen by its light", "by its line alone"])
def test_the_wedge_between_edge_and_frame_stays_the_walls(turn, lit):
    which, walls, g, light, true, lost = scene(turn)
    (wall, cloth), _ = SL.grounds(which, walls, g, light if lit else None)
    assert lost.sum() > 2000                                             # 225 px long, 20 px thick at its beginning
    wrong = (cloth & lost).sum() / lost.sum()
    over = (wall & ~true).sum() / lost.sum()
    print(f"cloth on the wedge {wrong:.0%}, wall beyond it {over:.0%}")
    assert wrong < (0.05 if lit else 0.35) and over < 0.1, "before: 74% and 100%. The line alone is a guess: the cloth hangs a little wavy"


def test_an_edge_that_ends_well_before_the_frame_is_left_alone():
    y, x = np.mgrid[0:H, 0:W]
    wall = (y < 200) & (x < 500)                                         # a square corner at the frame: nothing to carry on
    which = np.where(wall, 0, 1)
    a, b = which == 0, which == 1
    SL.carried(b, a)
    assert (a == wall).all() and (b == ~wall).all()
