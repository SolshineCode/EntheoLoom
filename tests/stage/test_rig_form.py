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


def test_the_quick_scan_takes_under_a_minute_keeps_to_the_flash_rule_and_is_right():
    y = Y.Yard(("trunk", "rock"), delay=0.45, **SMALL)
    cam, r = shot(y)
    e = right(y, r)
    assert r["seconds"] < 60 and abs(Q.seconds(cam) / r["seconds"] - 1) < 0.25, "and it says beforehand how long it takes"
    assert np.median(e) < 0.6 and np.percentile(e, 95) < 3 and r["trusted"] > 0.6 and not r["why"] and not r["no"] and r["moved"].mean() < 0.01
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
    assert r["seconds"] < 60 and np.median(e[trunk]) < 0.6 and trunk.sum() > 0.6 * (y.truth()[2] & (who == 1)).sum()
    assert r["moved"][who == 2].mean() > 5 * r["moved"][who == 1].mean() and any("moved" in w for w in r["why"])


def test_a_knocked_webcam_makes_it_begin_again():
    y = Y.Yard(("trunk", "rock"), events=[dict([("kind", "knock"), ("from", 24.0)])], **SMALL)
    said = []
    cam = Q.Steady(Light(y.display, y.clock), y.camera, y.clock, average=3, log=said.append)
    cam.measure_delay()
    y.clock.t = 16.0
    r = Q.scan(cam)
    assert said and "once more" in said[0] and np.median(np.hypot(r["px"] - y.truth(True)[0], r["py"] - y.truth(True)[1])[r["ok"]]) < 0.7


FAULTS = dict(bands=dict(flicker=0.10), tone=dict(tone=True, adapt=0.6), drift=dict(drift=0.05), walls=dict(bounce=0.2), all=dict(flicker=0.08, tone=True, adapt=0.6, drift=0.04, bounce=0.15))


@pytest.mark.parametrize("fault", FAULTS)
def test_bands_tones_drifting_light_and_bouncing_light_make_no_holes_and_are_not_movement(fault):
    """A bright wall behind a trunk, by a webcam as bad as the first real one, on which this scan was wrong without saying so."""
    y = Y.Yard(("trunk",), behind=0.9, **SMALL)
    for k, v in FAULTS[fault].items():
        setattr(y, k, v)
    _, r = shot(y)
    e = right(y, r)
    assert r["no"] == [] and r["fair"] > 0.97 and r["moved"].mean() < 0.02 and np.median(e) < 0.8 and np.percentile(e, 95) < 3


def test_bands_are_taken_out_and_nothing_else():
    rng = np.random.default_rng(1)
    phase, span = rng.uniform(0, 6.28, (120, 300)), rng.uniform(40, 200, (120, 300))
    clean = [span * (0.5 + 0.5 * np.cos(phase - k * np.pi / 2)) for k in range(4)]
    bands = [1 + 0.12 * np.sin(np.arange(120) / 5 + k * 2.0) for k in range(4)]
    out, strong = Q.evened([(c * b[:, None]).astype(np.float32) for c, b in zip(clean, bands)], span, np.ones(span.shape, bool))
    find = lambda t: np.angle(np.exp(1j * (np.arctan2(t[1] - t[3], t[0] - t[2]) - phase)))
    before, after = (np.abs(find(t)).mean() for t in ([c * b[:, None] for c, b in zip(clean, bands)], out))
    assert after < 0.35 * before and 0.05 < strong < 0.2
    same, none = Q.evened([c.astype(np.float32) for c in clean], span, np.ones(span.shape, bool))
    assert none < 0.01 and np.abs(find(same)).mean() < 0.01


def test_a_hole_in_a_plain_bright_wall_is_a_no_and_gaps_in_bark_are_not():
    y = Y.Yard(("trunk",), behind=0.9, **SMALL)
    v = y.view(0)
    r = dict(v, direct=y.truth()[2], trusted=0.95)
    assert Q.judge(r) == []
    hole = dict(r, ok=v["ok"] & ~((np.mgrid[0:360, 0:640][0] > 40) & (np.mgrid[0:360, 0:640][0] < 110) & (np.mgrid[0:360, 0:640][1] > 420)))
    assert "plain, well lit" in Q.judge(hole)[0] and Q.judge(dict(r, steady=dict(light=1.5)))
    y = Y.Yard(("bush",), **SMALL)
    v = y.view(0, lost=0.4)
    assert Q.judge(dict(v, direct=y.truth()[2], trusted=0.5)) == []


def test_a_bad_scan_never_reaches_stage_and_the_former_form_stays(tmp_path, capsys, two):
    from stage.rig import __main__ as C, scan as SC
    st = tmp_path / "state" / "form.npz"
    F.save(two, st)
    was = st.read_bytes()
    y = Y.Yard(("trunk", "rock"), behind=0.8, **SMALL)
    for p in (0, 1):
        v = y.view(p, seed=p)
        v["ok"][:110] = False
        (tmp_path / str(p)).mkdir()
        SC.save(dict(v, direct=y.truth()[2], weak=np.zeros_like(v["ok"]), steady={}, seconds=0, discarded=0, noise=1.0, outliers=0, lit=1.0, trusted=0.7, why=[]), tmp_path / str(p))
    args = ["form", str(tmp_path / "0"), str(tmp_path / "1"), "--use", str(tmp_path / "state"), "--out", str(tmp_path / "o")]
    assert C.main(args) == 1 and st.read_bytes() == was
    assert "NOT given it" in capsys.readouterr().out
    assert C.main(args + ["--anyway"]) == 0 and st.read_bytes() != was


def test_when_things_never_keep_still_the_careful_scan_hands_over_to_the_quick_one(tmp_path, capsys, monkeypatch):
    from stage.rig import __main__ as C
    calm = Y.Yard.__init__
    monkeypatch.setattr(Y.Yard, "__init__", lambda self, *a, **kw: calm(self, *a, **dict(kw, wind=0.06)))
    assert C.main(["form", "--sim", "yard", "--sim-small", "--session", str(tmp_path / "s")]) in (0, 1)
    said = capsys.readouterr().out
    assert "Going on with the quick scan" in said and list((tmp_path / "s").glob("quick-01"))


def test_a_dark_trunk_before_a_bright_wall_gets_a_second_longer_look(monkeypatch):
    def careful(second):
        y = Y.Yard(("trunk",), albedo=(0.003,), behind=0.8, noise=2.5, delay=0.45, **SMALL)
        cam = Q.Careful(Light(y.display, y.clock), y.camera, y.clock)
        cam.ready()
        with monkeypatch.context() as m:
            if not second:
                m.setattr(Q, "brighter", lambda *a: False)
            t, r = y.clock.now(), Q.careful(cam)
        trunk = (y.things() == 1) & y.truth()[2]
        e = np.hypot(r["px"] - y.truth()[0], r["py"] - y.truth()[1])
        return y, r, (r["ok"] & trunk).sum() / trunk.sum(), e[r["ok"] & trunk], y.clock.now() - t, y.camera.step
    _, a, one, _, short, step = careful(False)
    y, b, two, e, long, after = careful(True)
    print("trunk measured", one, two, "error", np.median(e), np.percentile(e, 95), "seconds", short, long)
    assert two > one + 0.10 and two > 0.6 and np.median(e) < 1.0 and np.percentile(e, 95) < 4 and long - short < 40 and step == after, "and the webcam is left as it was"
    wall = a["ok"] & (y.things() == 0)
    assert np.array_equal(a["px"][wall], b["px"][wall]) and b["ok"][wall].all(), "bright parts stay as they were measured"


def test_noisy_answers_of_a_dark_part_give_a_rough_depth_together_and_random_ones_none():
    y = Y.Yard(("trunk",), behind=0.8, **SMALL)
    v, exact = y.view(0), y.truth()
    trunk, rng = (y.things() == 1) & exact[2], np.random.default_rng(3)
    bad = dict(v, ok=v["ok"] & ~trunk, sigma=np.where(trunk, 3.0, 0.2).astype(np.float32), white=np.where(trunk, 20, v["white"]).astype(np.float32))
    noisy = dict(bad, **{k: np.where(trunk, e + rng.normal(0, 1.5, trunk.shape), v[k]).astype(np.float32) for k, e in zip(("px", "py"), exact)})
    r = F.lenses([noisy], LENSES)
    f = F.build(r, [noisy], walls=True, gap=0.0)
    z, who = y.truth_form(f.step)
    on, wall = f.here > 0.5, (who == 0)
    k = np.median(3.0 / f.z[on & wall])
    assert (on & (who == 1)).sum() > 0.6 * (who == 1).sum() and np.median(np.abs(f.z * k / np.where(who == 1, z, 1) - 1)[on & (who == 1)]) < 0.03
    wild = dict(bad, **{k: np.where(trunk, rng.uniform(0, n, trunk.shape), v[k]).astype(np.float32) for k, n in (("px", 960), ("py", 540))})
    g = F.faint(r, r["cameras"][0], r["off"][0], wild)
    assert g is None or len(g["X"]) < 0.05 * trunk.sum(), "chance answers do not agree with each other"


def test_a_dark_part_is_named_with_its_place():
    y = Y.Yard(("trunk",), behind=0.8, **SMALL)
    v = y.view(0)
    left = np.zeros_like(v["ok"])
    left[250:340, 20:140] = True
    r = dict(v, direct=np.ones_like(left), ok=v["ok"] & ~left, white=np.where(left, 25, 150).astype(np.float32))
    assert "lower left" in Q.dark_part(r)[0] and Q.dark_part(dict(r, ok=np.ones_like(left))) == []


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
    scans = [str(p) for p in sorted((tmp_path / "s").glob("careful-*"))]
    assert C.main(["form", scans[0], "--lens", str(lens), "--only", "1", "--out", str(tmp_path / "again")]) == 0
    assert "used: 1." in capsys.readouterr().out and (tmp_path / "again" / "form.png").is_file()
    assert C.main(["form", scans[0], "--out", str(tmp_path / "no")]) == 1 and "No form:" in capsys.readouterr().out
    assert C.main(["form", "--places", "1", "--sim", "yard"]) == 1 and C.main(["form", scans[0], "--only", "x"]) == 1
    (tmp_path / "x.json").write_text(json.dumps({}))
    assert C.main(["form", scans[0], "--lens", str(tmp_path / "x.json")]) == 1
