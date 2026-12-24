"""stage.rig.places: several places of the webcam: what each adds, and whether the projector kept its place."""
import numpy as np
import pytest

pytest.importorskip("cv2")

from stage.rig import places as PL, views as V  # noqa: E402


def test_scans_belong_together_through_each_other():
    t = PL.Together()
    t.add("a", {})
    t.add("b", {"a": "still"})
    t.add("c", {"a": "unknown", "b": "still"})
    assert t.of("c") == {"a": "still", "b": "still"}
    t.add("d", {"a": "moved", "b": "unknown", "c": "unknown"})
    assert t.of("d") == {"a": "moved", "b": "moved", "c": "moved"}, "what is true of one is true of all that belong to it"


def test_going_back_to_the_first_place_proves_those_between():
    t = PL.Together()
    for n in "abc":
        t.add(n, {})
    assert set(t.of("c").values()) == {"unknown"}
    assert not t.closed({"a": "unknown", "b": "unknown", "c": "unknown"}) and set(t.of("c").values()) == {"unknown"}
    assert t.closed({"a": "still"}) and t.of("c") == {"a": "still", "b": "still"}


def test_going_back_does_not_join_what_is_known_to_have_moved():
    t = PL.Together()
    t.add("a", {})
    t.add("b", {"a": "moved"})
    t.closed({"a": "still"})
    assert t.of("b") == {"a": "moved"}


def _flat(share):
    h, w = 180, 320
    y, x = np.indices((h, w))
    return dict(px=(x * 6 + 3).astype(np.float32), py=(y * 6 + 3).astype(np.float32), ok=x < share * w, size=(1920, 1080), white=np.full((h, w), 200.0), black=np.zeros((h, w)))


def test_what_a_place_added_and_when_to_stop(monkeypatch):
    one = PL.report([_flat(0.6)])
    assert one["worth"] and one["places"] == 1 and "one side" in one["next"] and "right" in one["next"]        # the right of the picture is missing
    monkeypatch.setattr(PL, "_depth", lambda v: (0.12, 25.0, [-0.5, -0.1]))
    two = PL.report([_flat(1.0), _flat(0.6)], one)
    assert two["added"] == pytest.approx(0.4, abs=0.02) and two["worth"] and "to the right" in two["next"] and "12%" in two["words"]
    monkeypatch.setattr(PL, "_depth", lambda v: (0.11, 26.0, [0.5, -0.5, -0.1]))
    three = PL.report([_flat(1.0), _flat(1.0), _flat(0.6)], two)
    assert not three["worth"] and three["added"] == 0 and "no longer worth it" in three["words"]
    monkeypatch.setattr(PL, "_depth", lambda v: (None, None, "They were made from nearly the same place."))
    again = PL.report([_flat(1.0), _flat(1.0)], one)
    assert again["worth"] and "nearly the same place" in again["words"]


def test_the_old_comparison_cannot_see_a_nudged_projector_but_the_marks_can():
    from stage.rig import picture as P, scan as SC, sim
    from stage.rig.capture import Shooter
    from stage.rig.light import Light
    r = sim.Room("uneven", projector=(960, 540), camera=(960, 540), marks=0.6)
    cam = Shooter(Light(r.display, r.clock), r.camera, r.clock)
    cam.expose()
    a = SC.scan(cam)
    q = P._go(np.array([[1, 0, 9.0], [0, 1, 4.0], [0, 0, 1]]), np.stack([a["px"].ravel(), a["py"].ravel()], 1).astype(float)).astype(np.float32)
    b = dict(a, px=q[:, 0].reshape(a["px"].shape), py=q[:, 1].reshape(a["py"].shape))
    assert V.compare(a, b)["verdict"] == "same", "if this ever fails, the old comparison has learnt it: good"
    assert PL.relation(a, a)[0] == "still" and PL.relation(a, b)[0] == "moved"


def test_what_nobody_saw_is_marked_and_the_way_to_turn_is_said():
    h, w = 180, 320
    y, x = np.indices((h, w))
    # the webcam sees only the right three quarters: the rest lies beyond the photo's left border
    v = dict(px=(x * 4.5 + 480).astype(np.float32), py=(y * 6 + 3).astype(np.float32), ok=np.ones((h, w), bool), size=(1920, 1080), white=np.full((h, w), 200.0), black=np.zeros((h, w)),
             photo=np.full((h, w, 3), 120, np.uint8))
    m = PL.unseen([v])
    assert m["share"] == pytest.approx(0.25, abs=0.02) and m["at"][0] < 480 and "Turn the webcam left (" in m["hint"], m["hint"]
    pic = PL.unseen_picture(v, m["mask"], (1920, 1080))
    red = (pic[..., 0].astype(int) - pic[..., 1]) > 60
    assert red[:, :440].mean() > 0.9 and not red[:, 520:].any()
    hole = dict(v, px=(x * 6 + 3).astype(np.float32), ok=~((x > 130) & (x < 190) & (y > 60) & (y < 120)))      # inside the photo, but nothing measured
    assert "hidden behind something" in PL.unseen([hole])["hint"]
    assert PL.unseen([_flat(1.0)])["hint"] == ""


def test_waiting_says_so():
    from stage.rig import sim
    from stage.rig.capture import Shooter
    from stage.rig.light import Light, flat
    r = sim.Room("flat", projector=(320, 200), camera=(320, 180), events=[dict([("kind", "person"), ("from", 1.0), ("to", 9.0)])])
    said = []
    cam = Shooter(Light(r.display, r.clock), r.camera, r.clock, log=said.append)
    while r.clock.now() < 12.0:
        cam.photo(flat((320, 200), 200), average=6)
    assert any(s.startswith("Waiting: something moves") for s in said) and "Still again: going on" in said, said
