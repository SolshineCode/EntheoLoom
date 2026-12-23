"""stage.rig.form, quick and sim_yard: the true form of a trunk, a bush and a rock from scans, without any flat wall."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("cv2")
from stage.mapping import forms as M  # noqa: E402
from stage.rig import form as F, quick as Q, roomfit as R, sim_yard as Y  # noqa: E402
from stage.rig.capture import Shooter  # noqa: E402
from stage.rig.light import Light  # noqa: E402
from stage.rig.room import Stop  # noqa: E402

SMALL = dict(projector=(960, 540), camera=(640, 360))
LENSES = dict(projector=dict(focal=664.5, centre=(480.0, 705.0), size=(960, 540)), cameras=Y.LENSES["cameras"])


@pytest.fixture(scope="module")
def yard():
    y = Y.Yard(**SMALL)
    return y, [y.view(p, seed=p) for p in (0, 1)]


@pytest.fixture(scope="module")
def two(yard):
    y, views = yard
    return F.build(F.lenses(views), views)


def judged(y, f):
    """(share of the light beside the things, share of each thing that is lit, median error of the depth)."""
    z, who = y.truth_form(f.step)
    on, there = f.here > 0.5, who > 0
    both = on & there
    k = np.median(z[both] / f.z[both])
    return (on & ~there).sum() / on.sum(), [((who == i + 1) & on).sum() / (who == i + 1).sum() for i in range(len(y.parts))], float(np.median(np.abs(f.z[both] * k / z[both] - 1)))


def test_the_form_is_found_from_two_places_without_knowing_any_lens(yard, two):
    beside, lit, off = judged(yard[0], two)
    assert beside < 0.06 and lit[0] > 0.85 and lit[2] > 0.7 and lit[1] > 0.7 and off < 0.004, "most of a bush of thin leaves is lit"
    assert np.isfinite(two.z).all() and (two.z > 0).all() and np.isfinite(two.broad).all() and two.report["words"]


def test_without_filling_between_the_leaves_no_light_passes_them(yard):
    y, views = yard
    beside, lit, _ = judged(y, F.build(F.lenses(views), views, gap=0.0))
    assert beside < 0.02 and lit[0] > 0.85


def test_one_place_is_enough_when_the_lenses_are_known(yard):
    y, views = yard
    f = F.build(F.lenses(views[:1], LENSES), views[:1])
    beside, lit, off = judged(y, f)
    assert beside < 0.06 and lit[0] > 0.7 and off < 0.005 and any("one scan cannot check" in w for w in f.report["words"])
    with pytest.raises(R.TooLittle, match="--lens"):
        F.lenses(views[:1])
    with pytest.raises(ValueError, match="measured at"):
        F.lenses(views[:1], Y.LENSES)


def test_beside_the_projector_no_depth_can_be_told():
    y = Y.Yard(("trunk",), **SMALL)
    with pytest.raises(R.TooLittle, match="side"):
        F.lenses([y.view(((0.02, -0.02, 0.0), (0, -1.0, 1.7)))], LENSES)


def test_the_wall_behind_is_left_out_unless_it_is_wanted():
    y = Y.Yard(("trunk", "rock"), behind=0.7, **SMALL)
    v = [y.view(p, seed=p) for p in (0, 1)]
    r = F.lenses(v)
    f = F.build(r, v)
    assert f.report["walls"] > 0.3 and judged(y, f)[1][0] > 0.8 and (f.here > 0.5).mean() < 0.35
    assert F.build(r, v, walls=True).report["share"] > f.report["share"] + 0.3
    one = F.build(r, v, only=[1])
    assert one.report["kept"] == [1] and one.report["share"] < f.report["share"]
    with pytest.raises(ValueError, match="no piece 99"):
        F.build(r, v, only=[99])


def test_lost_spots_are_filled_inside_and_never_past_the_edge(yard):
    y, _ = yard
    v = [y.view(p, seed=p, lost=0.5) for p in (0, 1)]
    f = F.build(F.lenses(v), v, step=4)
    beside, lit, off = judged(y, f)
    assert beside < 0.06 and lit[0] > 0.8 and off < 0.006


def test_what_moved_between_the_scans_gets_a_soft_edge_and_is_said(yard):
    y, views = yard
    r = F.lenses(views)
    v = [dict(views[0], moved=np.ones_like(views[0]["ok"])), views[1]]
    a, b = F.build(r, views), F.build(r, v)
    ramp = lambda f: ((f.here > 0.02) & (f.here < 0.98)).sum()
    assert ramp(b) > 1.5 * ramp(a) and any("moved" in w for w in b.report["words"])


def test_the_file_is_what_stage_reads_and_a_broken_one_is_refused(two, tmp_path):
    F.save(two, tmp_path / "st" / "form.npz")
    f = M.load(tmp_path / "st" / "form.npz")
    assert f.measured and f.size == (960, 540) and np.allclose(f.data[..., 0], two.z) and np.abs(f.data[..., 2] - two.here).max() < 0.003
    assert M.words(tmp_path / "st" / "form.npz") == two.report["words"] and M.words(tmp_path / "nothing") == []
    with np.load(tmp_path / "st" / "form.npz") as d:
        a = dict(d)
    for change in (dict(version=9), dict(z=a["z"] * np.nan), dict(here=a["here"] * 0)):
        np.savez(tmp_path / "bad.npz", **dict(a, **change))
        with pytest.raises(ValueError):
            M.load(tmp_path / "bad.npz")


# ------------------------------------------------------------------ the quick scan

def shot(y):
    cam = Q.Steady(Light(y.display, y.clock), y.camera, y.clock, average=3)
    cam.ready()
    return cam, Q.scan(cam)


def right(y, r):
    px, py, _ = y.truth()
    ok = r["ok"]
    return np.hypot(r["px"] - px, r["py"] - py)[ok]


def test_the_quick_scan_takes_half_a_minute_keeps_to_the_flash_rule_and_is_right():
    y = Y.Yard(("trunk", "rock"), delay=0.45, **SMALL)
    cam, r = shot(y)
    e = right(y, r)
    assert r["seconds"] < 35 and abs(Q.seconds(cam) / r["seconds"] - 1) < 0.25, "and it says beforehand how long it takes"
    assert np.median(e) < 0.6 and np.percentile(e, 95) < 3 and r["trusted"] > 0.6 and not r["why"] and r["moved"].mean() < 0.01
    starts = np.array([h[0] for h in y.display.history])
    assert np.diff(starts).min() >= 0.549 and min(h[1] for h in y.display.history) >= 0.4


def test_dark_wet_bark_still_gives_something_and_too_dark_is_said():
    y = Y.Yard(("trunk",), albedo=(0.05,), **SMALL)
    _, r = shot(y)
    assert r["ok"].sum() > 3000 and np.median(right(y, r)) < 1.0
    with pytest.raises(Stop, match="too dark or too wet"):
        shot(Y.Yard(("trunk",), albedo=(0.00001,), **SMALL))


def test_leaves_in_the_wind_never_stop_it_and_the_trunk_stays_right():
    y = Y.Yard(("trunk", "bush"), wind=0.03, **SMALL)
    _, r = shot(y)
    y.pose = 0
    who, e = y.things(), np.hypot(r["px"] - y.truth()[0], r["py"] - y.truth()[1])
    trunk = r["ok"] & (who == 1)
    assert r["seconds"] < 40 and np.median(e[trunk]) < 0.6 and trunk.sum() > 0.6 * (y.truth()[2] & (who == 1)).sum()
    assert r["moved"][who == 2].mean() > 5 * r["moved"][who == 1].mean() and any("moved" in w for w in r["why"])


def test_a_knocked_webcam_makes_it_begin_again():
    y = Y.Yard(("trunk", "rock"), events=[dict([("kind", "knock"), ("from", 24.0)])], **SMALL)
    said = []
    cam = Q.Steady(Light(y.display, y.clock), y.camera, y.clock, average=3, log=said.append)
    cam.measure_delay()
    y.clock.t = 16.0
    r = Q.scan(cam)
    assert said and "once more" in said[0] and np.median(np.hypot(r["px"] - y.truth(True)[0], r["py"] - y.truth(True)[1])[r["ok"]]) < 0.7


def test_the_long_scans_shooter_is_as_it_was():
    assert Q.Steady.photo is not Shooter.photo and Shooter.photo.__defaults__ == (None, False, 0.5)


# ------------------------------------------------------------------ the command

def test_the_command_scans_the_simulated_yard_and_gives_the_form_to_stage(tmp_path, capsys):
    from stage.rig import __main__ as C
    st = tmp_path / "state"
    assert C.main(["form", "--sim", "yard", "--sim-small", "--session", str(tmp_path / "s"), "--use", str(st)]) == 0
    said = capsys.readouterr().out
    assert "Scan 2 of 2: about" in said and "CARRY THE WEBCAM" in said and M.load(st / "form.npz").measured
    lens = next((tmp_path / "s").glob("form-*/lens.json"))
    scans = [str(p) for p in sorted((tmp_path / "s").glob("quick-*"))]
    assert C.main(["form", scans[0], "--lens", str(lens), "--only", "1", "--out", str(tmp_path / "again")]) == 0
    assert "used: 1." in capsys.readouterr().out and (tmp_path / "again" / "form.png").is_file()
    assert C.main(["form", scans[0], "--out", str(tmp_path / "no")]) == 1 and "No form:" in capsys.readouterr().out
    assert C.main(["form", "--places", "1", "--sim", "yard"]) == 1 and C.main(["form", scans[0], "--only", "x"]) == 1
    (tmp_path / "x.json").write_text(json.dumps({}))
    assert C.main(["form", scans[0], "--lens", str(tmp_path / "x.json")]) == 1
