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


def _known(tmp_path, shapes, T):
    """A store with surfaces that an earlier scan made at `shapes`, and the picture has moved by T since."""
    import numpy as np

    from stage.mapping import measured as MS
    from stage.mapping import surfaces as S
    r = Rig(tmp_path)
    surf = []
    for k, (name, ring) in enumerate(shapes.items(), 1):
        s = dict(S.new_surface(k, SIZE, name), cut=dict(rings=[ring]))
        surf.append(dict(s, auto=dict(scan="old", found=MS.shape_of(s))))
    r.store.command(dict(cmd="surf", op="replace", surfaces=surf))
    r.auto._moves = {"old": np.array(T, float)}
    return r


def _box(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def _proposals(*rings):
    from stage.mapping import surfaces as S
    return [dict(name=f"Thing {k}", surface=dict(S.new_surface(1, SIZE, f"Thing {k}"), cut=dict(rings=[q])), match=None) for k, q in enumerate(rings, 1)]


def test_sure_ones_get_their_name_unsure_ones_are_asked_about_and_strangers_get_none(tmp_path):
    move = [[1, 0, 200.0], [0, 1, 50.0], [0, 0, 1]]
    r = _known(tmp_path, {"Pot": _box(100, 100, 100, 100), "Fern": _box(300, 100, 100, 100), "Lamp": _box(500, 300, 60, 100), "Gone": _box(850, 100, 90, 90)}, move)
    p = _proposals(_box(300, 150, 104, 100), _box(545, 180, 100, 110), _box(100, 100, 100, 100))      # the pot; the fern has grown aside; a stranger where the pot WAS
    lost = r.auto._match(p)
    assert p[0]["match"] == 1 and p[0]["name"] == "Pot" and p[0]["surface"]["name"] == "Pot"
    assert p[1]["match"] is None and p[1]["name"] == "Thing 2" and p[1]["maybe"]["name"] == "Fern", "it asks, it does not name"
    assert p[2]["match"] is None and "maybe" not in p[2]
    assert set(lost) == {"Fern", "Lamp", "Gone"}
    r.auto.phase, r.auto.proposals = "review", [dict(q, key=k, view=0, use=True, kind="thing", outline=[]) for k, q in enumerate(p)]
    r.auto.command(dict(cmd="automap", op="set", i=1, same=True))
    assert r.auto.proposals[1]["name"] == "Fern" and r.auto.proposals[1]["match"] == 2 and "maybe" not in r.auto.proposals[1]
    with pytest.raises(ValueError, match="nothing to say yes"):
        r.auto.command(dict(cmd="automap", op="set", i=0, same=False))


def test_two_that_fit_alike_are_never_named(tmp_path):
    r = _known(tmp_path, {"Left leaf": _box(300, 100, 100, 100)}, [[1, 0, 100.0], [0, 1, 0], [0, 0, 1]])
    p = _proposals(_box(355, 100, 95, 100), _box(450, 100, 95, 100))
    r.auto._match(p)
    assert all(q["match"] is None for q in p)


def test_what_the_frame_cut_off_does_not_count_against_it(tmp_path):
    """The old picture ended in the middle of the cloth. More of it is seen now: it is the same cloth."""
    r = _known(tmp_path, {"Cloth": _box(500, 300, 460, 240)}, [[1, 0, -300.0], [0, 1, -200.0], [0, 0, 1]])
    p = _proposals(_box(200, 100, 700, 420))
    r.auto._match(p)
    assert p[0]["name"] == "Cloth"
