"""Pictures without a GPU and the shape-only face finder (stage/anchor_find.py)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import anchor_find as af  # noqa: E402
from stage import anchors as an  # noqa: E402

EYE_L, EYE_R, MOUTH = (-0.27, 0.22), (0.27, 0.22), (0.0, -0.33)       # as seen from the front (x right, y up)


def head(n=90, turn=0.0, dents=True):
    """An egg with two eye pits and a wide mouth hollow on the side it looks to (+Z turned by `turn` round the upright)."""
    def r(d):
        x, y, z = d
        rad = 0.78 * (1.0 - 0.12 * y)
        if dents and z > 0:
            for (ex, ey) in (EYE_L, EYE_R):
                rad -= 0.10 * math.exp(-((x - ex) ** 2 + (y - ey) ** 2) / 0.006)
            rad -= 0.08 * math.exp(-(x / 0.22) ** 2 - ((y - MOUTH[1]) / 0.05) ** 2)
        return rad
    c, s = math.cos(turn), math.sin(turn)

    def p(i, j):
        th, ph = math.pi * i / n, 2 * math.pi * j / (2 * n)
        d = (math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph))
        q = np.array(d) * r(d)
        return [c * q[0] + s * q[2], q[1], -s * q[0] + c * q[2]]
    tris = []
    for i in range(n):
        for j in range(2 * n):
            q = [p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)]
            tris += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    return np.array(tris)


def test_the_picture_has_the_model_s_outline_and_its_depth():
    t = head(40, dents=False)
    v = an.views((0, 0, 1), size=128)["front"]
    depth, shade = af.raster(t, v)
    solid = ~np.isnan(depth)
    k = 128 / (2 * v.reach)
    assert abs(solid.sum() - math.pi * (0.78 * k) ** 2) / solid.sum() < 0.12          # about the egg's disc
    assert not solid[2, 2] and solid[64, 64]
    assert depth[64, 64] == pytest.approx(0.78, abs=0.02) and depth[64, 64] >= np.nanmax(depth) - 0.01
    assert (shade[solid] > 0.2).mean() > 0.99 and shade[~solid].max() == 0.0
    inside = af._box(solid.astype(float), 2) > 0.99
    assert solid[inside].all()                                                       # no pinholes inside the outline
    again, _ = af.raster(t, v)
    assert np.array_equal(np.isnan(again), np.isnan(depth)) and np.nanmax(np.abs(again - depth)) == 0.0     # the same every time


def test_the_picture_for_placing_carries_a_grid_and_numbered_marks():
    t = head(30, dents=False)
    v = an.views((0, 0, 1), size=192)["front"]
    plain = np.asarray(af.picture(t, v, grid=False))
    grid = np.asarray(af.picture(t, v))
    marked = np.asarray(af.picture(t, v, marks=[(1, [0.0, 0.0, 0.78])]))
    assert plain.shape == (192, 192, 3) and (plain != grid).any() and (grid != marked).any()
    assert tuple(marked[96, 96 + 7]) == (255, 60, 60) or (marked[90:103, 90:112, 0] == 255).any()      # a ring where the point is
    from PIL import Image
    sheet = Image.new("RGB", (384, 192))
    af.picture(t, v, origin=(192, 0), canvas=sheet)
    a = np.asarray(sheet)
    assert a[:, :192].max() == 0 and a[:, 192:].max() > 0


def test_the_mirror_plane_of_a_turned_head_is_found():
    for turn in (0.0, 0.5):
        n, c, score = af.mirror_plane(head(60, turn))
        want = np.array([math.cos(turn), 0.0, -math.sin(turn)])
        assert abs(float(n @ want)) > 0.995 and score > 0.9, turn
        assert abs(float(c @ want)) < 0.05


@pytest.mark.parametrize("turn", [0.0, 0.7, math.pi])
def test_two_eyes_and_a_mouth_are_found_on_a_head_whichever_way_it_looks(turn):
    got = af.auto_find(head(90, turn))
    c, s = math.cos(turn), math.sin(turn)

    def where(xy):
        x, y = xy
        z = math.sqrt(max(1.0 - x * x - y * y, 0.0))
        d = np.array([x, y, z]) / np.linalg.norm([x, y, z]) * 0.72
        return np.array([c * d[0] + s * d[2], d[1], -s * d[0] + c * d[2]])
    for name, xy in (("eye_l", EYE_L), ("eye_r", EYE_R), ("mouth", MOUTH)):
        assert np.linalg.norm(np.array(got["points"][name]) - where(xy)) < 0.13, (name, got)
    names, pts = an.clean(got["points"])
    assert float(an.front(pts) @ [s, 0.0, c]) > 0.9               # eye_l is on the picture's left: the face looks out
    assert 0.3 < got["confidence"] <= 1.0 and len(got["notes"]) == 2


def test_a_shape_without_a_face_says_so_or_is_unsure():
    try:
        got = af.auto_find(head(60, dents=False))
    except an.AnchorError as ex:
        assert "by hand" in str(ex)
    else:
        assert got["confidence"] < 0.2
    with pytest.raises(an.AnchorError):
        af.auto_find(np.zeros((4, 3, 3)))


def test_a_pixel_just_off_the_model_still_means_the_model():
    t = head(30, dents=False)
    v = an.views((0, 0, 1), size=128)["front"]
    edge = 64 + 0.78 * 128 / (2 * v.reach)                          # the outline's right end, in pixels
    assert v.pick(t, edge + 6, 64) is None
    hit = af.pick_near(t, v, edge + 6, 64)
    assert hit is not None and hit[0] > 0.7 and abs(hit[1]) < 0.1
    assert af.pick_near(t, v, edge + 6 + af.NEAR_PX + 4, 64) is None and af.pick_near(t, v, 2, 2) is None
    assert np.allclose(af.pick_near(t, v, 64, 64), v.pick(t, 64, 64))
