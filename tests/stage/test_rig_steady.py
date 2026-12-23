"""Told apart: light that drifts (harmless), a camera that moved, a part of the room that changed; and which way to turn the camera.
Simulated rooms; no projector, no camera."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.rig import aim, capture, check as C, light as L, scan as SC, sim, steady  # noqa: E402

SMALL = dict(projector=(640, 400), camera=(640, 360))


def rig(scene="uneven", **kw):
    r = sim.Room(scene, **{**SMALL, **kw})
    cam = capture.Shooter(L.Light(r.display, r.clock), r.camera, r.clock)
    cam.said = []
    cam.log = cam.said.append
    return r, cam


def error(r, s, knocked=False):
    px, py, lit = r.truth(knocked)
    return float(np.median(np.hypot(s["px"] - px, s["py"] - py)[s["ok"]])), float((s["ok"] & lit).sum() / lit.sum())


# ------------------------------------------------------------------ the end of a scan beside its start

def test_a_lamp_that_dims_itself_costs_no_scan_and_hardly_any_accuracy(capsys):
    r0, cam0 = rig()
    calm = error(r0, SC.scan(cam0))
    r, cam = rig(events=[dict(kind="dim", **{"from": 5.0, "to": 40.0}, amount=0.22)])
    s = SC.scan(cam)
    e = error(r, s)
    with capsys.disabled():
        print(f"\n  steady light {calm[0]:.3f} px, {calm[1]:.1%}; dimmed by {1 - s['steady']['light']:.0%} (as photographed) {e[0]:.3f} px, {e[1]:.1%}")
    assert not any("again" in w for w in cam.said) and s["steady"]["ok"] and 0.85 < s["steady"]["light"] < 0.95 and s["steady"]["shift"] < 0.1
    assert e[0] < calm[0] + 0.05 and e[1] > calm[1] - 0.02


def test_a_knock_is_called_a_move_and_the_scan_is_repeated():
    r, cam = rig(events=[{"kind": "knock", "from": 15.0}])
    s = SC.scan(cam)
    assert any("moved (" in w and "again" in w for w in cam.said) and error(r, s, True)[0] < 0.4


@pytest.mark.parametrize("what", ["nothing", "darker", "moved", "thing", "bands", "gone"])
def test_each_cause_is_named(what):
    r, cam = rig("objects", texture=0.4)
    a = cam.photo(L.flat(r.psize, 255))
    lit = r.truth()[2]
    b = a + np.random.default_rng(3).normal(0, 1.0, a.shape)
    if what == "darker":
        b = a * 0.88
    if what == "moved":
        import cv2
        b = cv2.warpAffine(a, np.float32([[1, 0, 1.4], [0, 1, -0.8]]), a.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
    if what == "thing":
        b = a.copy()
        b[100:220, 460:540] *= 0.6
    if what == "bands":
        b = a * (1 + 0.05 * np.sin(np.arange(len(a)) / 9.0))[:, None]
    if what == "gone":
        b = a * 0.2
    d = steady.compare(a.astype(np.float32), b.astype(np.float32), lit)
    assert d["ok"] == (what in ("nothing", "darker", "bands")), d
    if what == "darker":
        assert abs(d["light"] - 0.88) < 0.01 and "no harm" in d["words"]
    if what == "moved":
        assert abs(d["dx"] - 1.4) < 0.15 and abs(d["dy"] + 0.8) < 0.15 and "moved" in d["words"] and "changed" not in d["words"]
    if what == "thing":
        assert d["shift"] < 0.3 and "something changed" in d["words"] and "moved" not in d["words"] and "right" in d["where"]


def test_the_check_stores_its_numbers_and_forgives_a_drift(tmp_path):
    _, cam = rig(events=[dict(kind="dim", **{"from": 5.0, "to": 40.0}, amount=0.2)])
    rep = C.check(cam, tmp_path, "test", say=lambda w: None)
    i = next(i for i in rep.items if i["name"] == "steadiness")
    assert i["state"] == "ok" and i["numbers"]["light"] < 0.97 and "drifted" in i["seen"] and {"shift", "changed"} <= set(i["numbers"])


# ------------------------------------------------------------------ aiming

def looked(**kw):
    r = sim.Room("flat", **{**SMALL, "camera": (640, 360), **kw})
    px, py, lit = r.truth()
    return aim.advise(px, py, lit, lit, r.psize)


@pytest.mark.parametrize("look, turn", [((0.9, -0.68, 2.0), "to the left"), ((-0.9, -0.68, 2.0), "to the right"), ((0.0, 0.1, 2.0), "up"), ((0.0, -1.5, 2.0), "down")])
def test_the_camera_is_turned_towards_what_is_missing(look, turn):
    a = looked(look=look)
    assert a["turn"] == f"Turn the camera {turn}." and a["missing"] and not a["hidden"], a


def test_too_close_is_answered_with_move_back_and_a_good_view_with_nothing():
    a = looked(camera_at=(0.1, -0.68, 1.1))
    assert a["turn"].startswith("Move the camera back") and set(a["out"]) >= {"left", "right"}
    a = looked()
    assert a["turn"] == "" and a["out"] == [] and a["share"] > 0.98 and a["hidden"] == []


def test_a_missing_top_inside_the_photo_is_not_an_aiming_fault():
    """As on the first real wall: the top could not be read, and the old words said to turn the camera to the left."""
    r = sim.Room("flat", **SMALL)
    px, py, lit = r.truth()
    ok = lit & (py > 80)
    a = aim.advise(px, py, ok, ok, r.psize)
    assert a["missing"] == ["top"] and a["hidden"] == ["top"] and a["turn"] == "" and "inside the photo" in a["words"]


def test_light_thrown_on_the_ceiling_is_not_the_picture_running_out(tmp_path):
    """The wall lights the rest of the room: it is bright up to the photo's edge, though the picture ends well inside it."""
    r, cam = rig("flat", bounce=0.35, ambient=0.01)
    white, black = cam.photo(L.flat(r.psize, 255)), cam.photo(L.flat(r.psize, 0))
    assert ((white - black)[:3] >= 14).mean() > 0.5, "the scene shows the fault"
    rep = C.check(cam, tmp_path, "test", say=lambda w: None)
    i = next(i for i in rep.items if i["name"] == "view")
    assert i["state"] == "ok" and i["numbers"]["fills"] < 0.9, i
    s = SC.scan(cam)
    assert s["trusted"] > 0.95 and not any("could be measured" in w for w in s["why"]), "bounced light is no unmeasured picture"
    assert (s["direct"] & ~r.truth()[2]).mean() < 0.02


def test_a_stop_time_too_far_off_says_the_latest_one_allowed():
    import time
    from types import SimpleNamespace as NS
    from stage.rig import __main__ as M, night as N
    far = time.strftime("%H:%M", time.localtime(time.time() - 3600))            # an hour ago: 23 hours from now
    with pytest.raises(ValueError, match=r"at most \d+ hours.*latest time you can give now is \d\d:\d\d") as e:
        M._seconds(NS(until=far, hours=None))
    latest = str(e.value).rsplit(" ", 1)[1]
    assert 0 < M._seconds(NS(until=latest, hours=None)) <= N.MAX_HOURS * 3600


def test_the_noise_a_scan_states_is_the_noise_it_has():
    r = sim.Room("uneven", projector=(1280, 800), camera=(960, 540), k1=0.0)
    px, py, lit = r.truth()
    n = lambda s: np.random.default_rng(s).normal(0, 0.35, px.shape)
    assert abs(SC.scatter(px + n(1), py + n(2), lit) - 0.35) < 0.03 and SC.scatter(px, py, lit) < 0.05
    assert np.isnan(SC.scatter(px, py, lit & (px < 5)))
    r, cam = rig()
    s = SC.scan(cam)
    px, py, _ = r.truth()
    true = 1.4826 * np.median(np.abs(s["px"] - px)[s["ok"]])
    assert 0.6 < np.median(s["sigma"][s["ok"]]) / true < 1.8


def test_dark_patterns_and_leaves_are_read_and_what_is_regained_is_mostly_right(capsys):
    r, cam = rig("objects", projector=(1280, 800), camera=(960, 540), checks=(2, 0.12, 0.05))
    s = SC.scan(cam)
    px, py, lit = r.truth()
    thing = (r.things() == 2) & lit
    e = np.hypot(s["px"] - px, s["py"] - py)
    before = float((s["ok"] & ~s["weak"] & thing).sum() / thing.sum())
    after = float((s["ok"] & thing).sum() / thing.sum())
    wrong = float((e[s["weak"]] > 3).mean())
    with capsys.disabled():
        print(f"\n  checked disc: {before:.0%} read by the old rules, {after:.0%} with the regained; {wrong:.1%} of those more than 3 px off")
    assert after > before + 0.1 and wrong < 0.1 and np.median(e[s["weak"]]) < 1.0


def test_a_knock_is_seen_on_a_wall_without_any_detail():
    r, cam = rig("flat", events=[{"kind": "knock", "from": 3.0}])
    a = cam.photo(L.flat(r.psize, 255), 2)
    r.clock.t = 5.0
    d = steady.compare(a, cam.photo(L.flat(r.psize, 255), 2), r.truth()[2])
    assert not d["ok"] and d["shift"] > 1.0 and "moved" in d["words"], d


def test_a_camera_that_creeps_while_it_warms_up_is_followed(capsys):
    kw = dict(projector=(1280, 800), camera=(960, 540))
    r0, cam0 = rig("objects", **kw)
    calm = error(r0, SC.scan(cam0))
    r, cam = rig("objects", creep=(-0.002, 0.008), **kw)
    s = SC.scan(cam)
    import cv2
    t = r.clock.now()
    px, py, lit = (cv2.warpAffine(np.asarray(v, np.float32), np.float32([[1, 0, -0.002 * t], [0, 1, 0.008 * t]]), (960, 540), borderMode=cv2.BORDER_REPLICATE) for v in r.truth())
    m = s["ok"] & (lit > 0.99)
    e = float(np.median(np.hypot(s["px"] - px, s["py"] - py)[m]))
    went = np.hypot(*s["steady"]["crept"])
    with capsys.disabled():
        print(f"\n  still camera {calm[0]:.3f} px; crept {went:.2f} photo px over the scan and followed: {e:.3f} px")
    assert 0.15 < went < 0.5 and e < calm[0] + 0.08 and s["steady"]["shift"] < 0.12


@pytest.mark.parametrize("when", [0.06, 0.3, 0.6, 0.9, 0.99])
@pytest.mark.parametrize("far", [0.6, 3.0])
def test_a_knock_is_never_taken_for_creep(when, far):
    """At any moment of the scan: the photos stay as they are, so that the check at the end sees the step and the scan is repeated."""
    import cv2
    from stage.rig.steady import wander
    rnd = np.random.default_rng(3)
    base = cv2.GaussianBlur(rnd.uniform(0, 255, (180, 320)).astype(np.float32), (0, 0), 3) * 3 % 255
    base = cv2.GaussianBlur(base, (0, 0), 1.5)
    at = np.linspace(0, 1, 22)
    move = lambda dx: cv2.warpAffine(base, np.float32([[1, 0, dx], [0, 1, 0]]), (320, 180), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    knocked = [(t, move(0.0 if t < when else far)) for t in at]
    photos = [p for _, p in knocked]
    out, crept = wander(photos, list(at), knocked, move(far))
    assert crept == (0.0, 0.0) and all(a is b for a, b in zip(out, photos))
    slow = [(t, move(0.4 * t)) for t in at]
    _, crept = wander([p for _, p in slow], list(at), slow, move(0.4))
    assert abs(crept[0] + 0.4) < 0.05, "and creep is still followed"
