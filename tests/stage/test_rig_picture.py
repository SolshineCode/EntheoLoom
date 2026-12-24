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
    assert d["moved"] is bool(kind) and abs(d["typical"] - far) < 1.0
    if kind:
        left = np.linalg.norm(P._go(d["turn"], q) - want, axis=1)
        with capsys.disabled():
            print(f"\n  webcam carried {np.linalg.norm(carry) * 100:.0f} cm: the picture was {far:.1f} px off, {np.median(left):.2f} px after the correction ({d['agree']} marks)")
        assert np.median(left) < 0.6 and left.max() < 3 and "put back" in d["words"]
        side = "left" if np.median(want - q, 0)[0] > 0 else "right"
        assert side in d["way"]


def test_a_bare_wall_gives_no_answer_and_never_a_wrong_one():
    for kind in ("", "shove"):
        r, cam, s = room(kind, marks=0.0, scene="flat")
        d = P.check(cam, s)
        assert d["moved"] is None and d["turn"] is None and d["who"] == "unknown" and "Too few" in d["words"]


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
