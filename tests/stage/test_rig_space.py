"""stage.rig.space: a whole room as one distance a pixel, from places that do not quite agree. Made-up rooms only."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
pytest.importorskip("cv2")
from stage.mapping import forms as M  # noqa: E402
from stage.rig import __main__ as RIG, form as FO, roomfit as R, sim_yard as Y, space as SP  # noqa: E402

SHAPE = (90, 160)


def scene():
    y, x = np.mgrid[:SHAPE[0], :SHAPE[1]]
    z = 1.0 + 0.0015 * x
    leaf = ((x - 70) / 18) ** 2 + ((y - 45) / 26) ** 2 < 1
    return np.where(leaf, 0.7 + 0.002 * (y - 45), z), leaf


def test_places_that_are_off_each_in_its_own_way_are_brought_together():
    z, leaf = scene()
    y, x = np.mgrid[-1:1:SHAPE[0] * 1j, -1:1:SHAPE[1] * 1j]
    each = np.stack([z * (1 + a * x + b * (1 / z - 1)) for a, b in ((0.0, 0.0), (0.004, 0.03), (-0.003, -0.02))])
    each[1][:, :30] = 0
    each[2][60:] = 0
    got, before, after = SP.agreed(each)
    assert before > 0.001 and after < before / 4
    one, many = SP.blended(got)
    assert (one > 0).all() and many.max() == 3
    k = np.median(z / one)
    assert np.percentile(np.abs(one * k / z - 1), 95) < 0.012
    assert np.abs(np.diff(np.where(leaf, np.nan, one), axis=1))[:, 1:].max(initial=0, where=~np.isnan(np.diff(np.where(leaf, np.nan, one), axis=1))[:, 1:]) < 0.012, "no seam where a place ends"


def test_one_that_saw_something_else_does_not_pull_the_others():
    z, _ = scene()
    odd = z.copy()
    odd[20:40, 100:130] = 0.6
    one, _ = SP.blended(np.stack([z, z * 1.0005, odd]))
    assert np.abs(one / z - 1).max() < 0.002


def test_a_thin_stem_goes_on_from_its_own_colour():
    z, _ = np.full(SHAPE, 1.0), None
    colour = np.full(SHAPE + (3,), 0.7)
    stem = np.zeros(SHAPE, bool)
    stem[20:70, 80:82] = True
    colour[stem] = (0.05, 0.4, 0.05)
    z[stem] = 0.0
    z[18:21, 78:84] = np.where(stem[18:21, 78:84], 0.7, 0)
    z[21:70, 78:84] = 0.0
    got, new = SP.flowed(z, colour, np.ones(SHAPE, bool))
    assert np.allclose(got[21:55, 80:82], 0.7) and np.allclose(got[25:70, 78], 1.0) and new[30, 80]


def rings(leaf, step):
    import cv2
    c, _ = cv2.findContours(leaf.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [(q[:, 0] + 0.5) * step for q in c]


def test_the_maps_outline_makes_a_ragged_leaf_whole_and_clears_what_smears_over_it():
    z, leaf = scene()
    bad, here = z.copy(), np.ones(SHAPE, np.float32)
    bad[40:50, 60:66] = 1.1                                                     # a hole in the leaf
    bad[30:40, 88:91] = 0.71                                                    # and a smear beside it
    s = SP.outlined(dict(z=bad, here=here, step=2), [rings(leaf, 2)], (320, 180))
    y, x = np.mgrid[:SHAPE[0], :SHAPE[1]]
    inner, outer = ((x - 70) / 16) ** 2 + ((y - 45) / 24) ** 2 < 1, ((x - 70) / 20) ** 2 + ((y - 45) / 28) ** 2 > 1
    assert np.abs(s["z"][inner] - z[inner]).max() < 0.03 and np.abs(s["z"][outer] - z[outer]).max() < 0.03
    assert s["rim"].shape == (180, 320) and s["rim"][90, 140] > 20 and s["rim"][90, 20] == -SP.FAR


def test_a_saved_map_gives_its_things(tmp_path):
    from stage.mapping import surfaces as S
    box = [[10, 10], [60, 10], [60, 50], [10, 50]]
    surf = [dict(S.new_surface(1, (320, 180)), role="wall"), dict(S.new_surface(2, (320, 180)), corners=box, role="object")]
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(dict(version=1, outputs=[dict(name="main", size=[320, 180], surfaces=surf)])))
    b.write_text(json.dumps(dict(size=[320, 180], surfaces=surf)))
    for p in (a, b):
        got = SP.mapped(p, (640, 360))
        assert len(got) == 1 and np.allclose(sorted(map(tuple, got[0][0])), sorted((2 * q[0], 2 * q[1]) for q in box))
    b.write_text("[1]")
    with pytest.raises(ValueError, match="b.json"):
        SP.mapped(b, (640, 360))


@pytest.fixture(scope="module")
def yard():
    y = Y.Yard(projector=(960, 540), camera=(640, 360))
    return [y.view(p, seed=p) for p in (0, 1)]


def test_from_scans_to_the_file_stage_reads(yard, tmp_path):
    r = FO.lenses(yard)
    s = SP.build(r, yard)
    p = tmp_path / "space.npz"
    unit = SP.save(s, r, p)
    f = M.load(p)
    with np.load(p) as d:
        assert d["light"].shape == f.data.shape[:2] + (3,) and np.allclose(d["seat"] * unit, r["cameras"][s["best"]].at) and d["walls"].shape[1:] == (6,)
        first = d["seat"].copy()
    SP.save(s, r, p, seat=2 if s["best"] == 0 else 1)
    with np.load(p) as d:
        assert not np.allclose(d["seat"], first)
    assert np.median(f.data[..., 0][f.data[..., 2] > 0.5]) == pytest.approx(1.0, abs=0.02)


def test_the_command_says_what_is_wrong(capsys, tmp_path):
    assert RIG.main(["space", str(tmp_path / "no")]) != 0
    said = capsys.readouterr()
    assert "two scans" in said.out + said.err
