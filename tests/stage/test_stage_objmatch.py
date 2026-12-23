"""Finding a known object in a scan (stage.mapping.objmatch) and measuring how well a picture sits (stage.rig.edges), in a simulated
room whose truth is known. The scans here are exact unless said otherwise: tools/object_sim.py does it with real stripes and noise."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
cv2 = pytest.importorskip("cv2")
from stage import meshes, shapes  # noqa: E402
from stage.mapping import objmatch as OM, pose as P  # noqa: E402
from stage.rig import edges as E, lens as LN, object_room as OR  # noqa: E402

BENT = LN.Lens(-0.06 * (0.5 / 0.72) ** 2, (960, 540))


def room(kind, yaw, radius, noise=0.0, **dims):
    data = shapes.glb(kind, dims)
    r = OR.ObjectRoom(meshes.load_glb(data), yaw=yaw, radius=radius, projector=(1280, 800), camera=(960, 540), k1=-0.06)
    px, py, lit = r.truth()
    rng = np.random.default_rng(0)
    return r, dict(px=px + rng.normal(0, noise, px.shape), py=py + rng.normal(0, noise, py.shape), ok=lit, size=(1280, 800))


@pytest.mark.parametrize("kind, yaw, radius, same, dims, most", [
    ("box", 35, 0.3, (), dict(width=420, height=280, depth=300), 0.6),
    ("box", 205, 0.3, (180,), dict(width=420, height=280, depth=300), 0.6),
    ("stairs", 25, 0.33, (), dict(width=480, height=330, depth=420, steps=3), 0.8),
    ("cylinder", 0, 0.25, range(1, 360), dict(width=280, height=420), 0.8)])
def test_an_object_is_found_where_it_stands(kind, yaw, radius, same, dims, most, capsys):
    r, scan = room(kind, yaw, radius, noise=0.1, **dims)
    m = OM.match(scan, r.local, None, BENT)
    e = r.off_by(m["p"], same)
    with capsys.disabled():
        print(f"\n  {kind} turned {yaw}: our light {np.median(e):.2f} px off, worst {e.max():.2f}; it says {m['off']:.2f} at {m['share']:.0%}")
    assert np.median(e) < most and e.max() < 4 * most and m["off"] < 0.3 and m["share"] > 0.9 and m["other"] is None and not m["doubt"]


def test_a_shape_that_looks_the_same_turned_comes_with_its_front_to_the_projector():
    r, _ = room("box", 35, 0.3, width=420, height=280, depth=300)
    back = r.truth_p @ np.diag([-1.0, 1.0, -1.0, 1.0])
    assert np.allclose(OM.to_the_front(back, r.local), r.truth_p) and np.allclose(OM.to_the_front(r.truth_p, r.local), r.truth_p)
    s, _ = room("stairs", 160, 0.3)
    assert np.allclose(OM.to_the_front(s.truth_p, s.local), s.truth_p), "stairs seen from behind are not turned round"
    c, _ = room("cylinder", 77, 0.25)
    p = OM.to_the_front(c.truth_p, c.local)
    _, rot, t = P.decompose(p)
    way = -rot.T @ t
    assert abs(np.degrees(np.arctan2(way[0], way[2]))) < 0.1 and c.off_by(p, range(360)).max() < 3


def test_it_says_why_it_found_nothing():
    r, scan = room("box", 35, 0.3)
    with pytest.raises(OM.NoMatch, match="too little"):
        OM.match(dict(scan, ok=np.zeros_like(scan["ok"])), r.local)
    empty = OR.ObjectRoom(meshes.load_glb(shapes.glb("box")), at=(9.0, 0.45, 1.5), radius=0.1, projector=(1280, 800), camera=(960, 540), k1=0.0)
    px, py, lit = empty.truth()
    with pytest.raises(OM.NoMatch, match="stands off the wall"):
        OM.match(dict(px=px, py=py, ok=lit, size=(1280, 800)), r.local)
    with pytest.raises(OM.NoMatch, match="triangles"):
        OM.match(scan, np.random.default_rng(0).random((16000, 3, 3)))


@pytest.mark.parametrize("kind, dims", [("box", dict(width=1000, height=60, depth=60)), ("cylinder", dict(width=300, height=200)), ("stairs", dict(width=300, height=200, depth=150))])
def test_the_wrong_model_is_refused(kind, dims):
    _, scan = room("box", 35, 0.3, noise=0.1)
    with pytest.raises(OM.NoMatch, match="does not fit|fits nothing"):
        OM.match(scan, meshes.load_glb(shapes.glb(kind, dims)).positions, None, BENT)


def test_wrong_measurements_are_doubted():
    _, scan = room("box", 35, 0.3, noise=0.1, width=420, height=280, depth=300)
    try:
        assert OM.match(scan, meshes.load_glb(shapes.glb("box", dict(width=420, height=300, depth=300))).positions, None, BENT)["doubt"]
    except OM.NoMatch:
        pass


# ------------------------------------------------------------------ the measure

def photo_of(quad, inside=200.0, outside=60.0, size=(400, 300), blur=0.8):
    big = np.full((size[1] * 8, size[0] * 8), outside, np.float32)
    cv2.fillPoly(big, [np.rint(np.asarray(quad) * 8 - 0.5).astype(np.int32)], inside)
    a = cv2.resize(big, size, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(a, (0, 0), blur) + np.random.default_rng(1).normal(0, 1.0, (size[1], size[0])).astype(np.float32)


def test_the_photos_tell_how_far_the_light_is_off_in_every_direction():
    face = np.array([(80, 60), (310, 75), (300, 240), (95, 225)], float)
    H = cv2.getPerspectiveTransform(np.array([(0, 0), (1, 0), (1, 1), (0, 1)], np.float32), face.astype(np.float32))
    for shift in ((0.0, 0.0), (0.02, 0.0), (0.0, -0.015), (-0.01, 0.02)):
        u = np.array([(0, 0), (1, 0), (1, 1), (0, 1)]) * (1 - 2 * E.INSET) + E.INSET + shift
        lit = photo_of(cv2.perspectiveTransform(u.astype(np.float32)[None], H)[0], 180, 10)
        off = E.face_off(photo_of(face), lit, face + np.array([2.0, -1.5]))
        assert np.abs(off - shift).max() < 0.002, (shift, off)
    assert E.face_off(photo_of(face, 60, 60), lit, face) is None, "a face that does not stand out cannot be measured"
    assert E.face_off(photo_of(face), photo_of(face, 10, 10), face) is None


def test_the_card_is_white_inside_and_even():
    c = E.card()[..., 0]
    assert abs((c / 255).mean() - (1 - 2 * E.INSET) ** 2) < 1e-3 and c[0].max() == 0 and c[320, 320] == 255
