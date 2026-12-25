"""Room scenes (stage/scenes/pack.py): kept by role, put onto any other room. No graphics, no engine."""
import copy
import json

import numpy as np
import pytest

pytest.importorskip("cv2")
from stage import model as md
from stage.mapping import surfaces as S
from stage.play import testroom
from stage.scenes import pack as P


def surf(sid, name, role, corners, **k):
    return dict(dict(id=sid, name=name, order=sid, enabled=True, role=role, shape="quad", corners=corners, source=dict(mode="full", rect=[0, 0, 1, 1])), **k)


def room(*surfaces, output=(1920, 1080)):
    return S.SurfaceSet.from_dict(dict(output=list(output), surfaces=list(surfaces)))


def box(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def studio():
    """Where the scenes are made: a cloth with the picture, two walls with something else, a leaf before the cloth."""
    return room(surf(1, "Wall", "wall", box(0, 0, 1920, 1080), source=dict(mode="rect", rect=[0.6, 0, 0.4, 1.0])),
                surf(2, "Cloth", "cloth", box(500, 100, 700, 900), source=dict(mode="rect", rect=[0.05, 0.05, 0.5, 0.9]), brightness=0.8),
                surf(3, "Leaf", "object", box(540, 700, 60, 250), content="solid", color=[0.1, 0.8, 0.3]))


def made(**k):
    return P.clean(json.loads(json.dumps(P.capture(studio(), name="One", **k))))


def shown(sset, sid, rect):
    """What of the picture can be seen on a surface: x0, y0, x1, y1."""
    u0, v0, u1, v1 = P.look_at(sset)[sid].window
    x, y, w, h = rect
    return x + u0 * w, y + v0 * h, x + u1 * w, y + v1 * h


def test_what_is_kept_has_no_place_in_it():
    p = made(tempo=104.0)
    text = json.dumps(p)
    assert not any(f'"{k}"' in text for k in ("corners", "mask", "cut", "rings", "warp", "auto", "feather", "inset", "boost", "id", "uid"))
    assert p["main"]["kind"] == "cloth" or p["main"]["kind"] == "wall"
    assert p["private"] is True and p["tempo"] == 104.0 and p["name"] == "One"
    assert p["parts"]["leaf"][0]["content"] == "solid" and p["parts"]["leaf"][0]["color"] == [0.1, 0.8, 0.3]


def made_for_cloth():
    s = studio()
    s.surfaces[0]["content"] = "glow"                                     # the picture itself is on the cloth alone
    return P.clean(P.capture(s, name="One"))


def test_on_the_same_room_nothing_changes():
    s = studio()
    s.surfaces[0]["content"] = "glow"
    f = P.fit(made_for_cloth(), s)
    assert f.main == 2 and abs(f.stretch - 1) < 0.02
    now = next(x for x in f.surfaces if x["id"] == 2)
    assert np.allclose(now["source"]["rect"], [0.05, 0.05, 0.5, 0.9], atol=0.02) and now["brightness"] == 0.8
    assert next(x for x in f.surfaces if x["id"] == 1)["content"] == "glow"


ROOMS = dict(
    wide_wall=lambda: room(surf(7, "Big wall", "wall", box(100, 200, 1700, 700))),
    narrow=lambda: room(surf(7, "Door", "wall", box(800, 40, 260, 1000))),
    steep=lambda: room(surf(7, "Side", "wall", [[200, 100], [900, 300], [900, 700], [200, 1000]])),
    small_picture=lambda: room(surf(7, "Wall", "wall", box(0, 0, 640, 400)), output=(640, 400)),
    half_hidden=lambda: room(surf(7, "Wall", "wall", box(0, 0, 1920, 1080)), surf(8, "Shelf", "object", box(0, 0, 900, 1080))),
    test_room=lambda: testroom.sset((1920, 1200)),
)


@pytest.mark.parametrize("name", ROOMS)
def test_in_every_room_all_that_must_be_seen_is_seen(name):
    p, sset = made_for_cloth(), ROOMS[name]()
    f = P.fit(p, sset)
    s = next(x for x in f.surfaces if x["id"] == f.main)
    x0, y0, x1, y1 = shown(sset, f.main, s["source"]["rect"])
    x, y, w, h = p["main"]["safe"]
    whole = x0 <= x + 0.012 and y0 <= y + 0.012 and x1 >= x + w - 0.012 and y1 >= y + h - 0.012
    assert whole or any("Not all of the main picture" in t for t in f.says), (name, s["source"], f.says)
    if name not in ("half_hidden",):
        assert whole, (name, s["source"]["rect"], (x0, y0, x1, y1))
    assert abs(f.stretch - 1) < 0.15 or any("wider" in t or "higher" in t for t in f.says)
    rx, ry, rw, rh = s["source"]["rect"]
    assert rx >= 0 and ry >= 0 and rx + rw <= 1.0001 and ry + rh <= 1.0001


@pytest.mark.parametrize("name", ROOMS)
def test_the_neighbours_part_of_the_picture_is_never_shown_and_a_drawing_that_can_change_its_shape_fills_the_surface(name):
    """One picture holds two: the main one in its left three fifths, what the walls get in the rest."""
    s = studio()
    s.surfaces[0]["content"] = "glow"
    s.surfaces[1]["source"] = dict(mode="rect", rect=[0.0, 0.0, 0.6, 1.0])
    l = dict(layer=md.Layer("x").to_json(), slot=md.ClipSlot(dict(id="gen:rings", name="Rings", beats=4, frames=1, fps=1)).to_json(), proportion=["gen/count"])
    for layers in ((), (l,)):
        p, sset = P.clean(P.capture(s, layers, name="Two in one")), ROOMS[name]()
        f = P.fit(p, sset)
        x, y, w, h = next(x for x in f.surfaces if x["id"] == f.main)["source"]["rect"]
        assert p["main"]["frame"] == [0.0, 0.0, 0.6, 1.0] and x >= 0 and x + w <= 0.6001 and y >= 0 and y + h <= 1.0001
    x0, y0, x1, y1 = shown(sset, f.main, (x, y, w, h))
    if name != "half_hidden":
        assert x0 <= 0.06 and x1 >= 0.54 and y0 <= 0.06 and y1 >= 0.94                      # nearly all of it, whatever the shape
    assert not any("wider" in t or "higher" in t for t in f.says)


def test_the_shapes_of_the_room_stay_as_they_are():
    sset = testroom.sset((1920, 1200))
    before = copy.deepcopy(sset.surfaces)
    f = P.fit(made_for_cloth(), sset)
    assert sset.surfaces == before
    for a, b in zip(before, f.surfaces):
        for k in ("id", "name", "order", "corners", "mask", "cut", "role", "shape", "feather", "warp", "inset", "surround"):
            assert a.get(k) == b.get(k), k


def test_a_cloth_is_preferred_and_anybody_may_choose_another():
    sset = room(surf(1, "Wall", "wall", box(0, 0, 900, 800)), surf(2, "Curtain", "cloth", box(1000, 0, 800, 700)))
    p = made_for_cloth()
    assert P.fit(p, sset).main == 2
    f = P.fit(p, sset, main=1)
    assert f.main == 1 and any('"Wall"' in t for t in f.says)
    with pytest.raises(ValueError, match="not there any more"):
        P.fit(p, sset, main=99)


def test_what_a_room_has_not_and_what_a_scene_has_not_is_said():
    f = P.fit(made_for_cloth(), room(surf(1, "Wall", "wall", box(0, 0, 1900, 900)), surf(2, "Pot", "object", box(100, 900, 80, 90))))
    said = " ".join(f.says)
    assert "Not in this room: leaves" in said
    assert "knows no pots: they get what the leaves had" in said
    q = made_for_cloth()
    q["parts"] = {}
    f = P.fit(q, studio())
    assert {s["content"] for s in f.surfaces if s["id"] != f.main} == {"black"} and any(t.startswith("Dark,") for t in f.says)


def test_without_a_mapping_and_without_a_picture_nothing_breaks():
    empty = room()
    f = P.fit(made_for_cloth(), empty)
    assert f.surfaces == [] and f.main is None and "Nothing is mapped" in f.says[0]
    p = P.clean(P.capture(empty, name="Plain"))
    assert p["main"] is None
    assert len(P.fit(p, studio()).surfaces) == 3


def test_the_clips_with_all_their_controls_come_along():
    c = md.Composition.new(2, 2)
    c.apply(dict(cmd="slot_set", deck=0, layer=1, column=0, clip=dict(id="gen:rings", name="Rings", beats=4, frames=1, fps=1)))
    c.apply(dict(cmd="set", path="clip/0/1/0/gen/count", value=7))
    c.apply(dict(cmd="set", path="layer/1/opacity", value=0.4))
    c.apply(dict(cmd="driver_add", path="layer/1/opacity", spec=dict(kind="lfo", mode="add", amount=0.2)))
    p = P.clean(json.loads(json.dumps(P.capture(studio(), [dict(layer=c.layers[1].to_json(), slot=c.slot(0, 1, 0).to_json(), proportion=["gen/count"])]))))
    l = p["layers"][0]
    slot, layer = md.ClipSlot.from_json(l["slot"]), md.Layer.from_json(l["layer"], "x")
    assert slot.gen.base("count") == 7 and layer.bank.base("opacity") == 0.4 and len(layer.bank.drivers("opacity")) == 1 and l["proportion"] == ["gen/count"]


@pytest.mark.parametrize("raw", [None, 7, {}, dict(format="x"), dict(format=P.FORMAT, version=99), dict(format=P.FORMAT, main=dict(safe=[0, 0, 1])), dict(format=P.FORMAT, main=dict(safe=[0, 0, float("nan"), 1], style={})),
                                 dict(format=P.FORMAT, main=7), dict(format=P.FORMAT, layers=[{}]), dict(format=P.FORMAT, parts=dict(wall=[7]))])
def test_a_broken_file_is_refused_in_words(raw):
    with pytest.raises(ValueError) as e:
        P.clean(raw)
    assert "scene" in str(e.value) and "Traceback" not in str(e.value)


def test_a_scene_is_private_unless_somebody_said_otherwise():
    for v, want in ((False, False), (True, True), (None, True), ("no", True), (0, True)):
        assert P.clean(dict(format=P.FORMAT, private=v))["private"] is want
    assert P.clean(dict(format=P.FORMAT))["private"] is True


def test_a_corner_that_is_cut_off_is_said():
    p = made_for_cloth()
    whole = P.fit(p, room(surf(1, "Cloth", "cloth", box(200, 100, 900, 800))))
    ring = [[200, 100], [1100, 100], [1100, 900], [200, 900]]
    cut = P.fit(p, room(surf(1, "Cloth", "cloth", box(200, 100, 900, 800), cut=dict(rings=[[[200, 420], *ring[1:]]], off=False))))
    assert not any("cut off" in t for t in whole.says) and any("cut off or covered" in t and any(f"about {n} %" in t for n in range(10, 26)) for t in cut.says), cut.says
