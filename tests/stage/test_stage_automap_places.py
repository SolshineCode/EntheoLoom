"""stage.mapping.automap: scans from several places of the webcam, guided: what each added, and whether the projector stood still."""
import json
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from stage.mapping import automap as A  # noqa: E402
from stage.mapping import outputs as O  # noqa: E402
from stage.rig import sim  # noqa: E402

SIZE = (960, 540)
FIRST, OTHER = dict(camera_at=(0.65, -0.35, -0.25)), dict(camera_at=(-0.75, -0.35, -0.2))
NUDGED = dict(events=[dict([("kind", "shove"), ("from", 0.0)])], shove=(0.012, -0.006, 0.0))


class Rig:
    def __init__(self, folder):
        self.store = O.MappingStore(None)
        self.store.attach_output(None, SIZE)
        self.kw = dict(FIRST)
        self.auto = A.AutoMap(self.store, folder, devices=self.devices, names=lambda: ["Sim cam"])

    def devices(self, wall, size, stopped, camera):
        r = sim.Room("uneven", projector=size, camera=(960, 540), marks=0.6, **self.kw)
        return r.display, r.camera, r.clock

    def do(self, op, **kw):
        self.auto.command(dict(kw, cmd="automap", op=op))
        end = time.time() + 200
        while self.auto.running and time.time() < end:
            time.sleep(0.02)
        assert not self.auto.running, self.auto.words
        return json.loads(self.auto.api()[1])


def test_two_places_and_back_to_the_first(tmp_path):
    r = Rig(tmp_path)
    with pytest.raises(ValueError, match="two scans"):
        r.do("settle", agree=True)
    p = r.do("scan", agree=True)["places"]
    assert p["places"] == 1 and p["worth"] and "Now move the laptop" in p["words"] and p["unsure"] == 0
    r.kw = dict(OTHER)
    d = r.do("scan", agree=True, more=True)
    p = d["places"]
    print(p)
    assert p["places"] == 2 and p["moved"] == 0
    if p["apart"] is not None:
        assert p["apart"] > 15
    if p["unsure"]:
        assert "Did the projector stand still" in p["still"]
        r.kw = dict(FIRST)
        d = r.do("settle", agree=True)
        assert "stood still" in d["photo_words"], d["photo_words"]
    assert d["places"]["unsure"] == 0 and "stood still" in d["places"]["still"] and d["scans"] == 2


def test_a_projector_nudged_in_between_is_found_and_the_old_scan_left_out(tmp_path):
    r = Rig(tmp_path)
    r.do("scan", agree=True)
    r.kw = dict(FIRST, **NUDGED)
    d = r.do("scan", agree=True, more=True)
    assert d["places"]["moved"] == 1 and d["places"]["places"] == 1 and "was moved" in d["places"]["still"], d["places"]
    d = r.do("room")
    assert "before the projector was moved" in d["words"] and d["room"]["scans"] == 1, d["words"]


def test_what_is_missing_is_shown_in_the_panel_and_in_still_red_on_the_wall(tmp_path):
    r = Rig(tmp_path)
    with pytest.raises(ValueError, match="scan first"):
        r.auto.command(dict(cmd="automap", op="unseen", on=True))
    assert r.auto.photo(A.UNSEEN) is None
    p = r.do("scan", agree=True)["places"]
    assert 0 <= p["missing"] < 1 and r.auto.photo(A.UNSEEN)[:2] == b"\xff\xd8"
    r.auto._on_the_wall = lambda size, make: setattr(r, "wall", make())
    d = r.do("unseen", on=True)
    assert d["red"] and not d["preview"] and d["still"] is None and r.wall.shape == (SIZE[1], SIZE[0], 3)
    assert not r.do("unseen", on=False)["red"]
    r.do("unseen", on=True)
    r.store.dark = True
    r.auto.tick()
    assert not r.auto.packet()["red"], "BLACKOUT takes it down"


def test_a_known_thing_keeps_its_name_and_look_at_a_new_spot(tmp_path, monkeypatch):
    """The projector is turned so far that nothing lies where it lay. The box and the plate are the same box and plate."""
    r = Rig(tmp_path)
    scene = ["objects"]
    monkeypatch.setattr(sim, "Room", lambda s, _real=sim.Room, **kw: _real(scene[0], **kw))
    r.do("scan", agree=True)
    r.do("apply")
    names = {}
    for s in r.store.output().set.surfaces:
        names[s["id"]] = f"Mine {s['id']}"
        r.store.command(dict(cmd="surf", op="rename", id=s["id"], name=names[s["id"]]))
        r.store.command(dict(cmd="surf", op="set", id=s["id"], brightness=0.4))
    r.kw = dict(FIRST, events=[dict([("kind", "shove"), ("from", 0.0)])], shove=(0.12, 0.03, 0.0))
    d = r.do("scan", agree=True)
    assert r.auto._moves, "the movement was seen"
    known = {p["name"] for p in d["proposals"] if p["match"] is not None}
    print(known, [p["name"] for p in d["proposals"]])
    assert len(known) >= 2 and known <= set(names.values())
    before = {s["id"]: json.dumps(s["corners"]) for s in r.store.output().set.surfaces}
    r.do("apply")
    after = {s["id"]: s for s in r.store.output().set.surfaces}
    kept = [i for i, n in names.items() if n in known]
    assert all(after[i]["name"] == names[i] and after[i]["brightness"] == 0.4 and json.dumps(after[i]["corners"]) != before[i] for i in kept), "name and look stay, the place is new"
