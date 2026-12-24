"""Live hands: signs, the person's own reference, and the guided check. The person here has other hands than the drawn one, and their points are misread as the networks misread them."""
import json

import numpy as np
import pytest

import hand_pictures as P
from stage.livehands import check as K, desk as D, gesture as G, signs as S
from test_stage_livehands_desk import Rig, hand

ORDER = {"open": P.POSES["open"], "fist": P.POSES["fist"], "index alone": P.POSES["point"], "middle alone": P.pose(.7, 1, .05, 1, 1, .5, .5), "ring alone": P.pose(.7, 1, 1, .05, 1, .5, .5),
         "little alone": P.pose(.7, 1, 1, 1, .05, .5, .5), **{f"touch {i}": P.touching(i) for i in (1, 2, 3, 4)}}


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    for k, v in (("READY", 0.7), ("SHOW", 0.8), ("FIRST", 0.3)):
        monkeypatch.setattr(K, k, v)


def through(rig, show=lambda s: ORDER[s["what"]], how="start", **k):
    rig.d.command(dict(check=how), "panel")
    n = 0
    while rig.d.check is not None and n < 30000:
        s = rig.d.check.steps[rig.d.check.i]
        rig.go(1 / 15, [hand(show(s), side, seed=n, **k) for side in (("left", "right") if s["hand"] == "both" else (s["hand"],))])
        n += 1
    return rig.d.checked


def test_a_clear_hand_is_read_right_in_every_step(tmp_path, capsys):
    rig = Rig(tmp_path).on()
    out = through(rig, noise=0.15)["result"]
    assert len(out["steps"]) == 25 == len(K.steps())
    assert all(r["found"] == 1 and r["fingers"] > 0.97 for r in out["steps"]), out
    for k, r in out["sums"].items():
        if r["right"] is not None:
            assert r["right"] > 0.95 and r["wrong"] < 0.02, (k, r, [(x["show"], x["hand"], x["right"]) for x in out["steps"]])
    files = list((tmp_path / "hand_checks").glob("*.npz"))
    assert len(files) == 1 and files[0].stat().st_size < 4_000_000
    with np.load(files[0], allow_pickle=False) as d:
        n = len(d["step"])
        assert n > 250 and "No pictures" in str(d["note"]) and json.loads(str(d["result"])) == out and len(json.loads(str(d["steps"]))) == 25
        assert d["points"].shape == (n, 21, 3) and d["flat"].shape == (n, 21, 2) and d["sign_closed"].shape == (n, 4, 4) and set(d["name"]) >= {"fist", "open", "gyan"}
    assert rig.d.packet()["checked"]["fist"]["right"] > 0.95
    capsys.readouterr()
    assert K.main([str(files[0])]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 26 and next(x for x in lines if x.startswith("right fist")).count("100%") == 4      # found, shown right, one reading right, right by the own reference


def misread(pose):
    """As the networks tend to: a closed finger is taken for half closed, a touch for a gap."""
    p = pose.copy()
    p[3:15] = np.where(p[3:15] > 0.8, 0.53, p[3:15])
    return p


def test_the_persons_own_reference_makes_a_misread_fist_a_fist(tmp_path):
    rig = Rig(tmp_path).on()
    show = lambda s: misread(ORDER[s["what"]])
    before = through(rig, show, noise=0.1)["result"]["sums"]["fist"]
    rig.d.command(dict(reference="use"), "panel")
    assert {"open", "fist"} <= set(rig.d.packet()["reference"]["right"]) and rig.kept[-1]["references"]["left"]["own"]
    after = through(rig, show, noise=0.1)["result"]["sums"]["fist"]
    assert before["right"] < 0.5 and before["wrong"] < 0.1 and after["right"] > 0.95, (before, after)      # before: unsure, not wrong
    again = D.clean_kept(json.loads(json.dumps(rig.kept[-1])))
    assert again["references"] == rig.kept[-1]["references"]
    rig.d.command(dict(reference="forget"), "panel")
    assert rig.d.packet()["reference"] == {}


def test_a_reference_that_makes_no_sense_is_not_taken(tmp_path):
    rig = Rig(tmp_path).on()
    through(rig, lambda s: P.POSES["rest"], how="short")
    with pytest.raises(ValueError, match="once more"):
        rig.d.command(dict(reference="use"), "panel")
    assert rig.d.c["references"] == {}
    r = S.References()
    assert S.References.read(dict(open=[1], fist=2)).numbers() == r.numbers() and S.References.read(None or {}).own == ()


def test_the_check_needs_the_camera_and_a_person_and_no_gesture_acts_meanwhile(tmp_path):
    rig = Rig(tmp_path)
    with pytest.raises(ValueError, match="camera on first"):
        rig.d.command(dict(check="start"), "panel")
    rig.on()
    for c in (dict(check="start"), dict(reference="use"), dict(reference="forget")):
        with pytest.raises(ValueError, match="by a person"):
            rig.d.command(c, "agent")
    with pytest.raises(ValueError, match="no finished check"):
        rig.d.command(dict(reference="use"), "panel")
    rig.d.command(dict(trigger=dict(gesture="fist", do="next")), "panel")
    rig.d.command(dict(check="short"), "panel")
    assert "fist" in [s["what"] for s in rig.d.check.steps] and len(rig.d.check.steps) == 12
    rig.go(0.9, [hand(P.POSES["fist"])])
    assert rig.got == [] and rig.d.packet()["check"]["say"].startswith("Right hand: open")
    rig.d.command(dict(check="stop"), "panel")
    rig.go(0.6, [hand(P.POSES["fist"])])
    assert [x[1] for x in rig.got] == ["fist"]


@pytest.mark.parametrize("gap", [0.0, 2.0])
def test_depth_alone_does_not_undo_a_touch_but_the_picture_does(gap):
    """The thumb's tip read too near to the camera: the picture still shows the tips together. Tips apart in the picture never touch."""
    from test_stage_livehands_retarget import person
    p = person(P.touching(1), turn=P.PALM)
    way = p[4, :2] - p[8, :2]
    p[4, :2] += gap * way / np.linalg.norm(way)
    p[4] += (0, 0, 1.6)
    _, t = S.judge(*S.measure(p), S.References())
    assert (t[0] > 0.5) == (gap == 0.0), t


def test_what_is_not_clear_is_unsure():
    assert G.shape([0.5, 0.5, 0.5, 0.5], [0, 0, 0, 0])[0] == G.UNSURE
    assert G.shape([0, 1, 1, 1], [0, 0, 0, 0])[0] == "point"
    assert G.shape([0, 0, 0, 0], [0.5, 0, 0, 0])[0] == G.UNSURE
    assert G.shape([0, 0.45, 0.5, 1], [0, 0, 0, 0])[0] == G.UNSURE
    s = G.Steady()
    assert [s(n, i * 0.05) for i, n in enumerate(["fist"] * 5 + [G.UNSURE] * 3 + ["fist"] * 2)][-6:] == ["fist"] * 6      # a moment of doubt changes nothing
