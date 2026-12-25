"""stage.rig: the webcam's lens bend, the separate things in a scan, and the drift check, against simulated rooms."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.mapping import surfaces as S, warp as W  # noqa: E402
from stage.rig import capture, drift as D, find as F, fit, lens as LN, light as L, scan as SC, sim  # noqa: E402
from stage.rig.room import Stop  # noqa: E402

SMALL = dict(projector=(640, 400), camera=(640, 360))
KEPT = {}


def scanned(scene="uneven", **kw):
    key = repr((scene, sorted(kw.items(), key=str)))
    if key not in KEPT:
        r = sim.Room(scene, **{**SMALL, **kw})
        cam = capture.Shooter(L.Light(r.display, r.clock), r.camera, r.clock)
        cam.measure_delay()
        KEPT[key] = (r, cam, SC.scan(cam))
    return KEPT[key]


def bend_of(r):
    return r.k1 * (0.5 * r.csize[0] / r.cf) ** 2


# ------------------------------------------------------------------ the lens

@pytest.mark.parametrize("scene", ["flat", "uneven", "objects"])
@pytest.mark.parametrize("k1", [-0.06, 0.0])
def test_the_lens_bend_is_found_from_the_scan(scene, k1):
    r, _, s = scanned(scene, k1=k1)
    e = LN.estimate(s)
    size = (640, 360)
    assert e["sure"] and abs(LN.Lens(e["lens"].bend, size).at_corner() - LN.Lens(bend_of(r), size).at_corner()) < 1.0


def crooked(r, surf):
    """How far the edges and middle lines of the picture on the wall are from straight, as a perfect lens at the camera's place
    would see them (px, worst line)."""
    t = np.linspace(0.02, 0.98, 40)
    worst = 0.0
    for k in (0.02, 0.5, 0.98):
        for st in (np.stack([t, np.full(40, k)], 1), np.stack([np.full(40, k), t], 1)):
            p = r.ideal(r.wall_at(fit.places(surf, st)))
            c = p - p.mean(0)
            worst = max(worst, float(np.abs(c @ np.linalg.svd(c, full_matrices=False)[2][1]).max()))
    return worst


def test_correcting_the_bend_makes_lines_straight_in_the_room_not_only_in_the_photo(capsys):
    r, _, s = scanned("uneven", k1=-0.15)
    e = LN.estimate(s)
    out = []
    for lens in (LN.straight((640, 360)), e["lens"]):
        p = F.propose(s, lens)[0]
        out.append(crooked(r, p["surface"]))
    with capsys.disabled():
        print(f"\n  a strongly bent webcam: lines on the wall off by {out[0]:.2f} px without the correction, {out[1]:.2f} px with it")
    assert out[0] > 1.5 and out[1] < 0.5


def test_a_lens_that_is_not_quite_what_we_assume_still_gets_better():
    r, _, s = scanned("uneven", k1=-0.12, k2=0.02, lens_off=(6.0, -4.0))
    e = LN.estimate(s)
    assert crooked(r, F.propose(s, e["lens"])[0]["surface"]) < 0.5 * crooked(r, F.propose(s, LN.straight((640, 360)))[0]["surface"])


def test_no_answer_is_said_and_not_guessed():
    s = dict(scanned("flat")[2])
    rng = np.random.default_rng(0)
    s["px"] = s["px"] + rng.normal(0, 25, s["px"].shape).astype(np.float32)
    s["py"] = s["py"] + rng.normal(0, 25, s["py"].shape).astype(np.float32)
    e = LN.estimate(s)
    assert not e["sure"] and e["lens"].bend == 0 and "could not be measured" in e["words"]


def test_undo_and_redo_are_each_others_inverse():
    lens = LN.Lens(-0.08, (640, 360))
    p = np.random.default_rng(1).uniform(0, 1, (50, 2)) * (640, 360)
    assert np.abs(lens.redo(lens.undo(p)) - p).max() < 0.01


# ------------------------------------------------------------------ the things

@pytest.mark.parametrize("scene, things", [("objects", {1: "face", 2: "shape"}), ("corner", {1: "face", 2: "face"}), ("flat", {}), ("uneven", {})])
def test_each_thing_in_the_picture_is_found_with_its_outline(scene, things, capsys):
    r, _, s = scanned(scene, projector=(1280, 800), camera=(960, 540))
    lens = LN.estimate(s)["lens"]
    got = F.propose(s, lens)
    lit, ids = r.truth()[2], r.things()
    assert got[0]["kind"] == "wall" and len(got) == 1 + len(things), [(p["name"], p["kind"]) for p in got]
    seen = {}
    for p in got[1:]:
        m = F.inside(p["outline"], ids.shape) & lit
        k = int(np.bincount(ids[m]).argmax())
        t = (ids == k) & lit
        seen[k] = (p["fill"], float((m & t).sum() / (m | t).sum()))
    with capsys.disabled():
        print(f"\n  {scene}: outline against the truth (overlap over union): {({k: round(v[1], 3) for k, v in seen.items()})}")
    assert {k: v[0] for k, v in seen.items()} == things and all(v[1] > 0.85 for v in seen.values())
    for p in got:
        assert p["trust"] == "good" and p["report"]["residual_p95"] < 1.0
        S.clean_surface(p["surface"], (1280, 800), strict=True)
    if scene == "uneven":
        assert W.active(got[0]["surface"]), "a bumpy wall gets a grid"
    if scene == "flat":
        assert not W.active(got[0]["surface"]), "a flat wall needs only its corners"


def test_a_box_front_is_filled_corner_to_corner():
    r, _, s = scanned("objects", projector=(1280, 800), camera=(960, 540))
    p = F.propose(s, LN.estimate(s)["lens"])[1]
    x0, y0, x1, y1, _ = r.scene["boxes"][0]
    on = r.wall_at(np.array(p["surface"]["corners"]) * 0.98 + np.mean(p["surface"]["corners"], 0) * 0.02)      # a hair inside
    want = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    assert np.abs(on[:, :2] - want).max() < 0.02, "within two centimetres of the real corners, two metres away"


def test_an_outline_can_be_changed_and_is_fitted_again():
    _, _, s = scanned("objects", projector=(1280, 800), camera=(960, 540))
    lens = LN.estimate(s)["lens"]
    p = {k: v for k, v in F.propose(s, lens)[0].items() if k != "mask"}
    p.update(outline=[[225, 315], [480, 315], [480, 427], [225, 427]], fill="face", cols=None, rows=None)
    q = F.build(s, lens, p)
    assert q["trust"] == "good" and q["report"]["measured"] > 0.95
    with pytest.raises(ValueError):
        F.build(s, lens, dict(p, outline=[[225, 315], [480, 315], [375, 427]]))


def test_nothing_measured_gives_no_proposals():
    s = dict(scanned("flat")[2])
    s["ok"] = np.zeros_like(s["ok"])
    assert F.propose(s) == []


# ------------------------------------------------------------------ drift

def moved(kind, scene="uneven", **kw):
    r = sim.Room(scene, **{**SMALL, **dict(dict(texture=0.25, ambient=0.05), **kw)}, events=[{"kind": k, "from": 60.0} for k in (kind or "").split()])
    cam = capture.Shooter(L.Light(r.display, r.clock), r.camera, r.clock)
    cam.measure_delay()
    s = SC.scan(cam)
    r.clock.t = 61.0
    t0, n = r.clock.now(), len(r.display.history)
    d = D.check(cam, s)
    assert r.clock.now() - t0 < 6.0 and len(r.display.history) - n <= 4
    return r, d


def test_nothing_moved():
    _, d = moved(None)
    assert not d["moved"] and d["who"] == "nothing" and d["typical"] < 0.3 and d["turn"] is None


@pytest.mark.parametrize("scene", ["uneven", "objects"])
def test_a_shoved_projector_is_told_and_the_correction_puts_the_picture_back(scene, capsys):
    r, d = moved("shove", scene)
    q = np.random.default_rng(1).uniform([80, 60], [560, 340], (300, 2))
    now = r.proj_pixel(r.wall_at(q), True)                              # where the same spots of the wall are reached from now
    s = S.new_surface(1, (640, 400), corners=[[100, 80], [540, 90], [530, 330], [110, 320]])
    st = S.SurfaceSet((640, 400), [s])
    st.apply(S.validate_cmd(dict(cmd="surf", op="warp_shape", id=1, shape="dome", amount=0.4)))
    s = st.get(1)
    t = D.turned(s, d["turn"], (640, 400))
    uv = np.random.default_rng(2).random((200, 2))
    before, after = fit.places(s, uv), fit.places(t, uv)
    want = r.proj_pixel(r.wall_at(before), True)
    off = [float(np.median(np.linalg.norm(p - want, axis=1))) for p in (before, after)]
    with capsys.disabled():
        print(f"\n  {scene}: the picture was {off[0]:.2f} px off its place, {off[1]:.2f} px after the correction")
    assert d["who"] == "projector" and abs(d["typical"] - np.median(np.linalg.norm(now - q, axis=1))) < 0.5 and off[0] > 2.5 and off[1] < 0.25


def test_a_moved_webcam_is_not_corrected():
    _, d = moved("knock")
    assert d["who"] in ("camera", "unknown") and d["turn"] is None and "webcam" in d["words"] and "still fits" not in d["words"]


def test_when_both_have_moved_it_never_says_that_the_mapping_fits():
    """What really happened: laptop and projector were both carried a little, and the webcam's own movement hid the projector's."""
    _, d = moved("knock shove")
    assert d["who"] == "unknown" and d["turn"] is None and d["moved"] and "perhaps the projector" in d["words"] and "Scan again" in d["words"] and "fits" not in d["words"]


@pytest.mark.parametrize("kind", ["knock", "shove"])
def test_with_nothing_to_go_by_it_says_it_does_not_know(kind):
    _, d = moved(kind, texture=0.0)
    assert d["who"] == "unknown" and d["turn"] is not None and "Look at the" in d["words"]


def test_too_far_asks_for_a_new_scan():
    _, d = moved("shove", shove=(0.05, 0.03, 0.02))
    assert d["moved"] and d["turn"] is None and "Scan again" in d["words"]


def test_another_projector_size_is_refused():
    r, cam, s = scanned("flat")
    with pytest.raises(ValueError, match="another size"):
        D.check(cam, dict(s, size=(1280, 800)))
    with pytest.raises(Stop):
        D.check(cam, dict(s, ok=np.zeros_like(s["ok"])))


def test_the_grid_fit_is_the_least_squares_answer_and_stays_small():
    """Solved in small parts: the same points as one big least squares gives, without holding every row at once."""
    import tracemalloc
    from stage.mapping import warp as W
    from stage.rig import fit
    rng = np.random.default_rng(4)
    st = rng.random((24000, 2))
    q = np.stack([900 * st[:, 0] + 30 * np.sin(5 * st[:, 1]), 500 * st[:, 1] + 20 * st[:, 0] ** 2], 1) + rng.normal(0, 0.4, (24000, 2))
    w = np.sqrt(rng.uniform(0.1, 1.0, len(q)))
    a, b = W.basis(12, st[:, 0], "smooth"), W.basis(12, st[:, 1], "smooth")
    rough = fit._rough(12, 12, 0.02 * np.sqrt(len(q) / 169))
    tracemalloc.start()
    got = fit._solve(a, b, q, rough, w)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    B = (b[:, :, None] * a[:, None, :]).reshape(len(q), -1) * w[:, None]
    want = np.linalg.lstsq(np.vstack([B, rough]), np.vstack([q * w[:, None], np.zeros((len(rough), 2))]), rcond=None)[0]
    assert np.abs(got - want).max() < 1e-6 and peak < 12e6


def test_the_patterns_one_by_one_are_the_patterns():
    from stage.rig import light as L
    for one, all_ in ((L.gray_each((640, 400)), L.gray_code((640, 400))), (L.waves_each((640, 400)), L.waves((640, 400)))):
        one = list(one)
        assert len(one) == len(all_) and all(x[:2] == y[:2] and all(np.array_equal(p, r) for p, r in zip(x[2:], y[2:])) for x, y in zip(one, all_))
    assert [(a, k) for a, k, _ in L.waves_each((640, 400), steps=(2,))] == [("x", 2), ("y", 2)]
