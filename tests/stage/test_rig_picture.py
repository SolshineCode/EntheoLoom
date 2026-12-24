"""stage.rig.picture: is the picture where it belongs, whoever was moved? In a made-up room whose wall has marks of its own, against what is exactly known."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.rig import capture, light as L, picture as P, scan as SC, sim  # noqa: E402

SIZE = dict(projector=(960, 600), camera=(960, 540))
SHOVE = (0.014, -0.009, 0.004)
KEPT = {}


def room(kind="", marks=0.6, scene="uneven", carry=(0.0, 0.0, 0.0), **kw):
    """(room, shooter, the scan made before). kind: what happens afterwards; carry: how far the webcam is then carried, metres."""
    key = (marks, scene)
    r = sim.Room(scene, marks=marks, shove=SHOVE, events=[{"kind": k, "from": 1000.0} for k in kind.split()], **{**SIZE, **kw})
    cam = capture.Shooter(L.Light(r.display, r.clock), r.camera, r.clock)
    cam.measure_delay()
    if key not in KEPT:
        KEPT[key] = SC.scan(cam)
    r.clock.t = 1001.0
    if any(carry):
        r.cam_at = r.cam_at + np.array(carry)
        r._maps = {}
    return r, cam, KEPT[key]


def truth(r, shoved):
    x, y = np.meshgrid(np.linspace(60, 900, 9), np.linspace(60, 540, 7))
    q = np.stack([x.ravel(), y.ravel()], 1)
    return q, r.proj_pixel(r.wall_at(q), shoved)


@pytest.mark.parametrize("carry", [(0, 0, 0), (0.12, -0.05, 0.08)])
@pytest.mark.parametrize("kind", ["", "shove"])
def test_only_the_projectors_own_movement_counts_wherever_the_webcam_stands(kind, carry, capsys):
    r, cam, s = room(kind, carry=carry)
    t, n = r.clock.now(), len(r.display.history)
    d = P.check(cam, s)
    q, want = truth(r, bool(kind))
    far = np.median(np.linalg.norm(want - q, axis=1))
    assert r.clock.now() - t < 6 and len(r.display.history) - n == 4 and max(h[3] for h in r.display.history[n:]) <= 210, "three dim still pictures and black"
    assert d["who"] == {(0, 0): "nothing", (0, 1): "camera", (1, 0): "projector", (1, 1): "both"}[bool(kind), any(carry)], d["words"]
    assert d["moved"] is bool(kind) and abs(d["typical"] - far) <= 1.5
    if kind:
        left = np.linalg.norm(P._go(d["turn"], q) - want, axis=1)
        with capsys.disabled():
            print(f"\n  webcam carried {np.linalg.norm(carry) * 100:.0f} cm: the picture was {far:.1f} px off, {np.median(left):.2f} px after the correction ({d['agree']} of {d['of']} parts)")
        assert np.median(left) < 1.5 and left.max() < 5 and "put back" in d["words"]
        side = "left" if np.median(want - q, 0)[0] > 0 else "right"
        assert side in d["way"]


def _bump(v, H):
    import cv2
    q = cv2.perspectiveTransform(np.stack([v["px"].ravel(), v["py"].ravel()], 1).astype(float)[:, None], np.array(H, float))[:, 0].astype(np.float32)
    return dict(v, px=q[:, 0].reshape(v["px"].shape), py=q[:, 1].reshape(v["py"].shape))


def test_a_cloth_that_hangs_otherwise_is_not_a_moved_projector_and_is_named():
    """What the first check on a real wall met: nothing had moved but a cloth, by 5 to 9 px, and it takes up a third of the picture."""
    _, _, s = room()
    b = _bump(s, np.eye(3))
    cloth = s["ok"] & (s["px"] > 600) & (s["py"] > 200)
    b["py"] = np.where(cloth, b["py"] + 7, b["py"]).astype(np.float32)
    f = P.compare(s, b)
    assert f.still and f.typical < 1 and any("right" in w for w in f.loose) and not any("left" in w for w in f.loose), f
    d = P.told(f, s["size"], 960)
    assert d["moved"] is False and "moved by itself" in d["words"]
    all_ = P.compare(s, _bump(b, [[1, 0, 9], [0, 1, 4], [0, 0, 1]]))
    assert not all_.still and all_.turn is not None and np.linalg.norm(np.median(P._go(all_.turn, [[200, 150], [300, 400], [150, 500]]) - [[200, 150], [300, 400], [150, 500]], 0) - [9, 4]) < 1.0


def test_edges_are_looked_for_where_the_picture_lies_now():
    """After a big move an edge is nowhere near its old place: what lies there by chance must not vote."""
    w, h = 960, 540
    y, x = np.indices((h, w))
    old = dict(px=x.astype(np.float32), py=y.astype(np.float32), ok=np.ones((h, w), bool), white=np.where((x > 450) & (y > 200), 60.0, 200.0), black=np.zeros((h, w)), size=(w, h))
    M = np.array([[1, 0, 90.0], [0, 1, -40.0], [0, 0, 1]])
    new = dict(old, px=(x + 90).astype(np.float32), py=(y - 40).astype(np.float32), ok=(x + 90 < w) & (y >= 40))
    e = P.edges(old, new, np.array([[1, 0, 86.0], [0, 1, -37.0], [0, 0, 1]]))
    off = ((P._go(M, e[:, :2]) - e[:, :2]) * e[:, 2:4]).sum(1) - e[:, 4]
    assert len(e) > 8 and np.abs(off).max() < 0.3


def test_where_no_marks_are_the_answer_says_it_is_not_sure():
    rng = np.random.default_rng(3)
    size, M = (1920, 1080), np.array([[1.02, 0.01, 180.0], [0.005, 1.03, 90.0], [1e-5, 1e-5, 1]])
    p = rng.uniform([1000, 400], [1900, 1070], (300, 2))                 # marks only at the lower right
    q = P._go(M, p) + rng.normal(0, 0.8, p.shape)
    T, d = P._best(M, p, q, np.zeros((0, 5)), size, P.STILL, False)
    assert d[-1, -1] < 1.5 and d[0, 0] > 3 * d[-1, -1] and d[0, 0] == d.max()
    d = d * 6 / d[0, 0] if d[0, 0] < 6 else d
    assert "upper left" in P.vague(d) and "lower right" not in P.vague(d)
    assert P.doubt_at(d, [[1, 1]], size)[0] == pytest.approx(d[0, 0], abs=0.01) and P.doubt_at(d, [[1919, 1079]], size)[0] == pytest.approx(d[-1, -1], abs=0.01)


def test_an_answer_that_is_not_sure_enough_never_puts_anything_back():
    f = P.Fit(np.array([[1, 0, -12.0], [0, 1, 0], [0, 0, 1]]), False, 1.0, 8, 11, 100, 10, (), 1.0, 19.0)
    d = P.told(f, (1920, 1080), 1280)
    assert d["moved"] and d["turn"] is None and "12 projector pixels too far right" in d["words"] and "only a scan can tell" in d["words"]
    assert P.told(f._replace(unsure=2.0), (1920, 1080), 1280)["turn"] is not None


def test_a_bare_wall_gives_no_answer_and_never_a_wrong_one():
    for kind in ("", "shove"):
        r, cam, s = room(kind, marks=0.0, scene="flat")
        d = P.check(cam, s)
        assert d["moved"] is None and d["turn"] is None and d["who"] == "unknown" and "Too little" in d["words"]


def test_another_room_is_not_taken_for_a_moved_one():
    _, _, s = room()
    _, _, o = room(marks=0.61, scene="objects")
    o = dict(o, white=o["white"][:, ::-1], black=o["black"][:, ::-1])
    assert P.compare(s, o).turn is None


def test_another_resolution_is_refused():
    r, cam, s = room()
    with pytest.raises(ValueError, match="another size"):
        P.check(cam, dict(s, size=(1920, 1200)))


def test_the_way_is_said_as_a_person_sees_it():
    """Every spot of the wall is now reached from 20 px further left: what belongs there is drawn 20 px to its right."""
    d = P.moved(np.array([[1, 0, -20.0], [0, 1, 0.5], [0, 0, 1]]), (1920, 1080))
    assert d["way"] == "right" and d["typical"] == 20.0


def test_the_projectors_view_shows_the_room_and_not_the_webcams_place():
    r, cam, s = room()
    a, known = P.projector_view(s, 480)
    r, cam, _ = room(carry=(0.12, -0.05, 0.08))
    b, there = P.projector_view(SC.scan(cam), 480)
    both = known & there
    assert a.shape == (300, 480) and both.mean() > 0.8 and np.corrcoef(a[both], b[both])[0, 1] > 0.9
