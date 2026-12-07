"""stage.timeline: the arrangement model, its edits and undo, the player's events, automation and recording."""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import timeline as tl  # noqa: E402

CLIP = {"id": "clip-a", "name": "Clip A", "beats": 4, "frames": 48, "fps": 24}


def blk(a, layer=1, start=0.0, length=4.0, slot=10, **kw):
    return a.add("block", layer=layer, start=start, length=length, slot=slot, **kw)


def kinds(evs):
    return [(e["kind"], e["beat"]) for e in evs]


def run(p, total, step, epoch=0):
    out = []
    n = int(round(total / step))
    for _ in range(n):
        out += p.advance(step, epoch)
    return out


# ------------------------------------------------------------------ model and validation

def test_add_each_kind_gets_stable_prefixed_ids():
    a = tl.Arrangement()
    b = blk(a)
    c = a.add("cue", beat=4, deck=0, column=2)
    m = a.add("marker", beat=8, name="Drop")
    s = a.add("section", start=0, end=8, name="Intro", hold=True)
    p = a.add("point", path="layer/0/opacity", beat=0, value=0.5)
    assert [x[0] for x in (b, c, m, s, p)] == ["b", "c", "m", "s", "p"]
    assert len({b, c, m, s, p}) == 5
    assert a.get(b)["kind"] == "block" and a.get(p)["path"] == "layer/0/opacity"
    assert a.counts() == dict(blocks=1, cues=1, markers=1, sections=1, lanes=1, points=1)


def test_ids_are_never_reused_after_remove():
    a = tl.Arrangement()
    b1 = blk(a)
    a.remove(b1)
    b2 = blk(a)
    assert b1 != b2


@pytest.mark.parametrize("fields,msg", [
    (dict(layer=0, start=0, length=4, slot=1), "layer"),
    (dict(layer=1, start=-1, length=4, slot=1), "start"),
    (dict(layer=1, start=0, length=0, slot=1), "length"),
    (dict(layer=1, start=0, length=float("nan"), slot=1), "length"),
    (dict(layer=1, start=0, length=4), "slot or a clip"),
    (dict(layer=1, start=0, length=4, slot=1, clip=CLIP), "slot or a clip"),
    (dict(layer=1, start=0, length=4, slot=True), "slot"),
    (dict(layer=1, start=0, length=4, clip={"id": ""}), "clip"),
    (dict(layer=1, start=0, length=4, slot=1, transition={"kind": "wipe"}), "transition"),
    (dict(layer=1, start=0, length=4, slot=1, colour="red"), "unknown field"),
    (dict(layer="1", start=0, length=4, slot=1), "layer"),
])
def test_bad_block_is_rejected_and_changes_nothing(fields, msg):
    a = tl.Arrangement()
    rev = a.revision
    with pytest.raises(ValueError, match=msg):
        a.add("block", **fields)
    assert a.revision == rev and a.counts()["blocks"] == 0 and a._undo == []


def test_block_with_own_clip_and_transition():
    a = tl.Arrangement()
    b = a.add("block", layer=2, start=4, length=8, clip=CLIP, transition={"kind": "fade", "beats": 2})
    g = a.get(b)
    assert g["slot"] is None and g["clip"]["id"] == "clip-a" and g["transition"]["kind"] == "fade"


def test_other_kinds_validate():
    a = tl.Arrangement()
    for kind, f in [("cue", dict(beat=1, deck=99, column=0)), ("cue", dict(beat=1, deck=0, column=64)),
                    ("marker", dict(beat=1, name="  ")), ("marker", dict(beat=1, name=5)),
                    ("section", dict(start=4, end=4, name="x")), ("section", dict(start=0, end=4, name="x", hold=1)),
                    ("point", dict(path="a", beat=0, value=1)), ("point", dict(path="layer/0/opacity", beat=0, value=1, curve="step")),
                    ("point", dict(path="layer/0/opacity", beat=0, value=float("inf"))), ("nope", {})]:
        with pytest.raises(ValueError):
            a.add(kind, **f)
    assert a.counts() == dict(blocks=0, cues=0, markers=0, sections=0, lanes=0, points=0)


def test_limits(monkeypatch):
    monkeypatch.setattr(tl, "MAX_BLOCKS", 3)
    monkeypatch.setattr(tl, "MAX_LANES", 2)
    monkeypatch.setattr(tl, "MAX_POINTS", 2)
    a = tl.Arrangement()
    for i in range(3):
        blk(a, start=i * 10)
    with pytest.raises(ValueError, match="at most 3"):
        blk(a, start=99)
    a.add("point", path="a/b", beat=0, value=0)
    a.add("point", path="a/b", beat=1, value=0)
    with pytest.raises(ValueError, match="points on a lane"):
        a.add("point", path="a/b", beat=2, value=0)
    a.add("point", path="a/c", beat=0, value=0)
    with pytest.raises(ValueError, match="lanes"):
        a.add("point", path="a/d", beat=0, value=0)


def test_real_limits_are_the_documented_ones():
    assert (tl.MAX_BLOCKS, tl.MAX_LANES, tl.MAX_POINTS) == (2000, 200, 5000)


# ------------------------------------------------------------------ edits

def test_move_resize_set_remove():
    a = tl.Arrangement()
    b = blk(a, start=0, length=4)
    a.move(b, beat=8, layer=2)
    g = a.get(b)
    assert (g["start"], g["layer"], g["length"]) == (8.0, 2, 4.0)
    a.resize(b, length=2)
    assert a.get(b)["length"] == 2.0
    a.resize(b, end=14)
    assert a.get(b)["length"] == 6.0
    a.resize(b, start=6)                                     # left edge: the right edge stays at 14
    g = a.get(b)
    assert (g["start"], g["length"]) == (6.0, 8.0)
    a.set(b, clip=CLIP)
    g = a.get(b)
    assert g["slot"] is None and g["clip"]["id"] == "clip-a"
    a.set(b, slot=7)
    g = a.get(b)
    assert g["slot"] == 7 and g["clip"] is None
    a.remove(b)
    assert a.get(b) is None
    with pytest.raises(ValueError, match="no such item"):
        a.remove(b)


def test_rejected_edit_changes_nothing():
    a = tl.Arrangement()
    b = blk(a, start=4)
    before, rev, undo = json.dumps(a.to_json()), a.revision, len(a._undo)
    for bad in (lambda: a.move(b, beat=-1), lambda: a.resize(b, length=0), lambda: a.set(b, slot=None),
                lambda: a.set(b, nonsense=1), lambda: a.move(b, value=1), lambda: a.move("zz", beat=1),
                lambda: a.set(b, transition={"kind": "x"}), lambda: a.move(b, beat=1, snap=-1)):
        with pytest.raises(ValueError):
            bad()
    assert json.dumps(a.to_json()) == before and a.revision == rev and len(a._undo) == undo


def test_marker_section_cue_edits():
    a = tl.Arrangement()
    m = a.add("marker", beat=4, name="A")
    a.move(m, beat=6)
    a.set(m, name="B")
    assert (a.get(m)["beat"], a.get(m)["name"]) == (6.0, "B")
    s = a.add("section", start=8, end=16, name="Build")
    a.move(s, beat=12)                                       # keeps its length
    assert (a.get(s)["start"], a.get(s)["end"]) == (12.0, 20.0)
    a.resize(s, end=24)
    a.set(s, hold=True)
    assert a.get(s)["end"] == 24.0 and a.get(s)["hold"] is True
    with pytest.raises(ValueError):
        a.resize(s, end=12)
    c = a.add("cue", beat=2, deck=0, column=1)
    a.set(c, column=3, transition={"kind": "cut"})
    assert a.get(c)["column"] == 3 and a.get(c)["transition"]["kind"] == "cut"
    with pytest.raises(ValueError):
        a.resize(m, end=3)


def test_points_edit_and_lane_follows():
    a = tl.Arrangement()
    p1 = a.add("point", path="layer/0/opacity", beat=8, value=1.0)
    p2 = a.add("point", path="layer/0/opacity", beat=0, value=0.0)
    assert [p["id"] for p in a.to_json()["lanes"]["layer/0/opacity"]] == [p2, p1]        # sorted by beat
    a.move(p2, beat=12, value=0.3)
    assert [p["id"] for p in a.to_json()["lanes"]["layer/0/opacity"]] == [p1, p2]
    a.set(p1, curve="smooth")
    with pytest.raises(ValueError, match="lane"):
        a.set(p1, path="layer/1/opacity")
    a.remove(p1)
    a.remove(p2)
    assert a.to_json()["lanes"] == {}


@pytest.mark.parametrize("snap,beat,want", [(0.25, 1.1, 1.0), (0.25, 1.13, 1.25), (1, 2.5, 3.0), (1, 2.49, 2.0), (4, 5.9, 4.0),
                                            (4, 6.0, 8.0), (None, 1.1234, 1.1234), (0, 1.1, 1.1)])
def test_snap_rounds_beat_fields(snap, beat, want):
    a = tl.Arrangement()
    m = a.add("marker", beat=beat, name="x", snap=snap)
    assert a.get(m)["beat"] == pytest.approx(want)


def test_snap_on_block_start_length_and_move():
    a = tl.Arrangement()
    b = a.add("block", layer=1, start=1.1, length=0.1, slot=1, snap=1)
    g = a.get(b)
    assert (g["start"], g["length"]) == (1.0, 1.0)          # a snapped length never collapses below one grid step
    a.move(b, beat=6.6, snap=4)
    assert a.get(b)["start"] == 8.0
    a.resize(b, end=13.2, snap=4)
    assert a.get(b)["length"] == 4.0


# ------------------------------------------------------------------ overlaps

def test_later_starting_block_cuts_the_earlier_one_short():
    a = tl.Arrangement()
    b1 = blk(a, start=0, length=8)
    b2 = blk(a, start=4, length=8)
    r = {x["id"]: x for x in a.resolved_blocks()}
    assert r[b1]["end"] == 4.0 and r[b2]["end"] == 12.0
    assert a.get(b1)["length"] == 8.0                       # the data is untouched
    a.move(b2, beat=20)
    assert {x["id"]: x["end"] for x in a.resolved_blocks()}[b1] == 8.0


def test_same_start_the_later_created_block_wins():
    a = tl.Arrangement()
    b1 = blk(a, start=4, length=4)
    b2 = blk(a, start=4, length=2)
    assert [x["id"] for x in a.resolved_blocks()] == [b2]
    assert b1 != b2


def test_overlap_is_per_layer():
    a = tl.Arrangement()
    blk(a, layer=1, start=0, length=8)
    blk(a, layer=2, start=4, length=8)
    assert sorted(x["end"] for x in a.resolved_blocks()) == [8.0, 12.0]


def test_long_block_cut_by_one_that_is_itself_cut():
    a = tl.Arrangement()
    b1 = blk(a, start=0, length=100)
    b2 = blk(a, start=4, length=100)
    b3 = blk(a, start=10, length=1)
    r = {x["id"]: x["end"] for x in a.resolved_blocks()}
    assert (r[b1], r[b2], r[b3]) == (4.0, 10.0, 11.0)


# ------------------------------------------------------------------ undo / redo

def test_undo_redo_restore_everything_including_ids():
    a = tl.Arrangement()
    b = blk(a)
    a.move(b, beat=4)
    rev = a.revision
    assert a.undo() and a.get(b)["start"] == 0.0 and a.revision > rev
    assert a.undo() and a.get(b) is None
    assert not a.undo()
    assert a.redo() and a.get(b)["start"] == 0.0
    assert a.redo() and a.get(b)["start"] == 4.0
    assert not a.redo()
    assert a.redo() is False


def test_new_edit_clears_redo_and_undo_is_bounded():
    a = tl.Arrangement()
    for i in range(tl.UNDO_DEPTH + 30):
        a.add("marker", beat=i, name=f"m{i}")
    assert len(a._undo) == tl.UNDO_DEPTH
    a.undo()
    assert a._redo
    a.add("marker", beat=500, name="z")
    assert not a._redo
    n = 0
    while a.undo():
        n += 1
    assert n == tl.UNDO_DEPTH


def test_gesture_id_merges_into_one_undo_step():
    a = tl.Arrangement()
    b = blk(a)
    for x in range(1, 6):
        a.move(b, beat=x, g="drag1")
    assert a.get(b)["start"] == 5.0
    a.undo()
    assert a.get(b)["start"] == 0.0
    a.move(b, beat=9, g="drag2")
    a.move(b, beat=10, g="drag3")
    a.undo()
    assert a.get(b)["start"] == 9.0


def test_undo_of_a_point_edit_and_remove():
    a = tl.Arrangement()
    p = a.add("point", path="layer/0/opacity", beat=0, value=0.5)
    a.remove(p)
    assert a.to_json()["lanes"] == {}
    a.undo()
    assert a.to_json()["lanes"]["layer/0/opacity"][0]["id"] == p


# ------------------------------------------------------------------ files

def full():
    a = tl.Arrangement()
    ids = dict(b=blk(a, start=4, length=8), b2=a.add("block", layer=2, start=0, length=4, clip=CLIP, transition={"kind": "iris", "beats": 1}),
               c=a.add("cue", beat=16, deck=0, column=3), m=a.add("marker", beat=8, name="Drop"),
               s=a.add("section", start=8, end=16, name="Drop", hold=True))
    ids["p1"] = a.add("point", path="layer/0/opacity", beat=0, value=0.0, curve="smooth")
    ids["p2"] = a.add("point", path="layer/0/opacity", beat=8, value=1.0)
    return a, ids


def test_json_round_trip_keeps_ids_and_content():
    a, ids = full()
    d = a.to_json()
    text = json.dumps(d)
    b = tl.Arrangement.from_json(json.loads(text))
    assert b.to_json() == d
    for i in ids.values():
        assert b.get(i) == a.get(i)
    assert b.add("marker", beat=1, name="new") not in ids.values()


def test_ids_stay_stable_through_edits_undo_and_round_trip():
    a, ids = full()
    a.move(ids["b"], beat=20)
    a.undo()
    a.redo()
    b = tl.Arrangement.from_json(a.to_json())
    assert b.get(ids["b"])["start"] == 20.0
    assert sorted(x["id"] for x in b.to_json()["blocks"]) == sorted([ids["b"], ids["b2"]])


def test_next_id_survives_a_round_trip_after_removal():
    a = tl.Arrangement()
    b = blk(a)
    a.remove(b)
    c = tl.Arrangement.from_json(a.to_json())
    assert blk(c) != b


def test_newer_version_is_refused_everything_else_loads():
    with pytest.raises(ValueError, match="newer"):
        tl.Arrangement.from_json(dict(format=tl.FORMAT, version=tl.VERSION + 1))
    for raw in (None, 5, "x", [], {}, {"version": "2"}, {"version": True}):
        assert isinstance(tl.Arrangement.from_json(raw), tl.Arrangement)


HOSTILE = [
    dict(blocks="no", cues=5, lanes=[], markers={}, sections=None),
    dict(blocks=[None, 5, "x", [], {"layer": 1}, {"layer": 1, "start": "a", "length": 1, "slot": 1}], cues=[{"beat": float("nan")}]),
    dict(blocks=[dict(id="b1", layer=1, start=0, length=4, slot=1), dict(id="b1", layer=1, start=8, length=4, slot=1),
                 dict(id="c9", layer=1, start=16, length=4, slot=1), dict(id=7, layer=1, start=24, length=4, slot=1)]),
    dict(lanes={"bad path": [{"beat": 0, "value": 1}], "a/b": "no", "c/d": [None, {"beat": 1, "value": 2, "curve": "zig"},
                                                                         {"beat": 2, "value": 3}, [("beat", 1)]], 5: []}),
    dict(sections=[dict(start=8, end=4, name="x"), dict(start=0, end=4, name="ok", hold="yes")], markers=[dict(beat=1, name="")]),
    dict(blocks=[dict(layer=1, start=1e308, length=1e308, slot=1), dict(layer=10 ** 400, start=0, length=1, slot=1)]),
    dict(next_id="x"), dict(next_id=-5), dict(next_id=10 ** 30),
]


@pytest.mark.parametrize("raw", HOSTILE)
def test_hostile_json_never_raises_and_gives_a_valid_arrangement(raw):
    a = tl.Arrangement.from_json(raw)
    again = tl.Arrangement.from_json(json.loads(json.dumps(a.to_json())))
    assert again.to_json() == a.to_json()
    ids = [x["id"] for k in ("blocks", "cues", "markers", "sections") for x in a.to_json()[k]]
    ids += [p["id"] for pts in a.to_json()["lanes"].values() for p in pts]
    assert len(ids) == len(set(ids))


def test_hostile_json_details():
    a = tl.Arrangement.from_json(HOSTILE[2])
    ids = [b["id"] for b in a.to_json()["blocks"]]
    assert len(ids) == 4 and len(set(ids)) == 4 and "b1" in ids      # the repeated and the wrong-letter ids were replaced
    a = tl.Arrangement.from_json(HOSTILE[3])
    assert list(a.to_json()["lanes"]) == ["c/d"] and len(a.to_json()["lanes"]["c/d"]) == 1
    a = tl.Arrangement.from_json(HOSTILE[4])
    assert [s["name"] for s in a.to_json()["sections"]] == ["ok"] and a.to_json()["sections"][0]["hold"] is False \
        or a.to_json()["sections"] == []


def test_load_enforces_limits(monkeypatch):
    monkeypatch.setattr(tl, "MAX_BLOCKS", 5)
    raw = dict(blocks=[dict(layer=1, start=i, length=1, slot=1) for i in range(50)])
    assert len(tl.Arrangement.from_json(raw).to_json()["blocks"]) == 5


def test_revision_is_its_own_counter():
    a = tl.Arrangement()
    assert a.revision == 0
    blk(a)
    assert a.revision == 1
    assert tl.Arrangement.from_json(a.to_json()).revision == 0


# ------------------------------------------------------------------ playback: events

def test_blocks_and_cues_fire_in_order_at_exact_beats():
    a = tl.Arrangement()
    b1 = blk(a, layer=1, start=0, length=4, slot=11)
    b2 = blk(a, layer=1, start=4, length=4, slot=12)
    c = a.add("cue", beat=6, deck=0, column=2)
    p = tl.Player(a)
    p.play()
    evs = run(p, 10, 0.5)
    assert [(e["kind"], e["beat"], e["id"]) for e in evs] == [
        ("block_start", 0.0, b1), ("block_end", 4.0, b1), ("block_start", 4.0, b2), ("cue", 6.0, c), ("block_end", 8.0, b2)]
    assert [e["followed"] for e in evs if e["kind"] == "block_end"] == [True, False]
    assert evs[0]["slot"] == 11 and evs[0]["layer"] == 1 and evs[-2]["column"] == 2


def test_long_frame_keeps_order_and_skips_nothing():
    a = tl.Arrangement()
    ids = []
    for i in range(10):
        ids.append(blk(a, layer=1 + i % 3, start=i * 2.0, length=1.5, slot=1))
        a.add("cue", beat=i * 2.0 + 1.0, deck=0, column=i)
    a.add("section", start=5, end=9, name="S")
    p = tl.Player(a)
    p.play()
    one = p.advance(0.0, 0) + p.advance(25.0, 0)
    q = tl.Player(a)
    q.play()
    many = q.advance(0.0, 0) + run(q, 25, 0.01)
    assert kinds(one) == kinds(many)
    assert [e["beat"] for e in one] == sorted(e["beat"] for e in one)
    assert sum(1 for e in one if e["kind"] == "block_start") == 10 and sum(1 for e in one if e["kind"] == "cue") == 10
    assert len([e for e in one if e["kind"] == "section_enter"]) == 1
    assert all(0.0 <= e["elapsed"] <= 25.0 for e in one)
    assert one[5]["elapsed"] == pytest.approx(one[5]["beat"])


def test_never_fires_twice_and_events_at_frame_edges_belong_to_one_frame():
    a = tl.Arrangement()
    blk(a, start=1.0, length=1.0)
    p = tl.Player(a)
    p.play()
    p.advance(0.0, 0)
    got = []
    for step in (0.5, 0.5, 0.5, 0.5, 0.5):                 # frames end exactly on 0.5, 1.0, 1.5, 2.0, 2.5
        got.append(kinds(p.advance(step, 0)))
    assert got == [[], [("block_start", 1.0)], [], [("block_end", 2.0)], []]


def test_first_advance_after_play_fires_what_is_at_the_start():
    a = tl.Arrangement()
    b = blk(a, start=0, length=4)
    a.add("cue", beat=0, deck=0, column=0)
    p = tl.Player(a)
    p.play()
    evs = p.advance(0.0, 0)
    assert sorted(e["kind"] for e in evs) == ["block_start", "cue"]
    assert p.advance(0.0, 0) == []


def test_play_in_the_middle_of_a_block_starts_it_with_chase():
    a = tl.Arrangement()
    b = blk(a, start=0, length=8)
    p = tl.Player(a)
    p.seek(5)
    p.play()
    evs = p.advance(1.0, 0)
    assert [(e["kind"], e["beat"], e["chase"]) for e in evs] == [("block_start", 5.0, True), ("block_end", 8.0, False)][:1] + \
        [] or evs[0]["chase"] is True
    assert evs[0]["id"] == b
    assert p.pos == 6.0


def test_nothing_happens_when_stopped_and_stop_keeps_the_position():
    a = tl.Arrangement()
    blk(a, start=0, length=4)
    p = tl.Player(a)
    assert p.advance(10, 0) == [] and p.pos == 0.0
    p.play()
    p.advance(2.0, 0)
    p.stop()
    assert p.advance(5, 0) == [] and p.pos == 2.0 and not p.playing


def test_bad_delta_is_ignored():
    p = tl.Player(tl.Arrangement())
    p.play()
    for d in (float("nan"), float("inf"), -1.0, "x", None, 10 ** 6):
        p.advance(d, 0)
    assert p.pos == 0.0


def test_epoch_change_holds_position():
    a = tl.Arrangement()
    blk(a, start=4, length=4)
    p = tl.Player(a)
    p.play()
    p.advance(2.0, 0)
    assert p.advance(100.0, 1) == [] and p.pos == 2.0       # a resync: hold, do not jump
    assert p.advance(0.0, 1) == []
    evs = p.advance(2.5, 1)
    assert kinds(evs) == [("block_start", 4.0)] and p.pos == 4.5


def test_seek_while_playing_ends_and_starts_the_right_blocks():
    a = tl.Arrangement()
    b1 = blk(a, layer=1, start=0, length=8)
    b2 = blk(a, layer=1, start=16, length=8)
    b3 = blk(a, layer=2, start=0, length=32)
    p = tl.Player(a)
    p.play()
    p.advance(1.0, 0)
    p.seek(18)
    evs = p.advance(1.0, 0)
    assert p.pos == 19.0
    got = {(e["kind"], e["id"]) for e in evs}
    assert got == {("block_end", b1), ("block_start", b2)}
    assert next(e for e in evs if e["kind"] == "block_end")["followed"] is True
    p.seek(40)
    evs = p.advance(0.0, 0)
    assert {(e["kind"], e["id"]) for e in evs} == {("block_end", b2), ("block_end", b3)}


def test_seek_onto_an_event_fires_it():
    a = tl.Arrangement()
    c = a.add("cue", beat=8, deck=0, column=1)
    p = tl.Player(a)
    p.play()
    p.advance(0.0, 0)
    p.seek(8)
    assert [e["id"] for e in p.advance(0.0, 0)] == [c]
    assert p.advance(1.0, 0) == []


def test_section_enter_and_section_at():
    a = tl.Arrangement()
    s = a.add("section", start=4, end=8, name="Build")
    p = tl.Player(a)
    p.play()
    evs = run(p, 6, 1)
    assert [(e["kind"], e["beat"], e["name"]) for e in evs] == [("section_enter", 4.0, "Build")]
    assert p.section()["id"] == s
    run(p, 3, 1)
    assert p.section() is None


def test_marker_jump_now_and_on_the_bar():
    a = tl.Arrangement()
    m = a.add("marker", beat=32, name="Drop")
    b = blk(a, start=32, length=4)
    p = tl.Player(a)
    p.play()
    p.advance(5.5, 0)
    p.jump(m, "bar")
    assert p.state()["jump"] == dict(marker=m, at=8.0)
    evs = p.advance(3.0, 0)                                  # crosses the bar line at 8
    assert [e["kind"] for e in evs] == ["jump", "block_start"]
    assert evs[0]["beat"] == 8.0 and evs[0]["to"] == 32.0 and evs[1]["beat"] == 32.0 and evs[1]["id"] == b
    assert p.pos == pytest.approx(32.0 + 0.5)
    p.jump(m)
    assert p.pos == 32.0
    with pytest.raises(ValueError):
        p.jump("m999")
    with pytest.raises(ValueError):
        p.jump(m, "year")


# ------------------------------------------------------------------ loops

def test_loop_wrap_events_and_position():
    a = tl.Arrangement()
    b = blk(a, start=0, length=4)
    p = tl.Player(a)
    p.set_loop(0, 4)
    p.play()
    evs = p.advance(0.0, 0) + p.advance(9.0, 0)
    ks = kinds(evs)
    assert ks[0] == ("block_start", 0.0)
    assert ks.count(("loop_wrap", 4.0)) == 2
    assert ks.count(("block_end", 4.0)) == 2                 # ends exactly at the loop end do fire
    assert ks.count(("block_start", 0.0)) == 3
    assert p.pos == pytest.approx(1.0)
    assert all(e["id"] == b for e in evs if e["kind"].startswith("block"))


def test_loop_wrap_exact_over_10000_wraps_no_drift():
    a = tl.Arrangement()
    blk(a, start=0, length=2)
    a.add("cue", beat=1, deck=0, column=0)
    p = tl.Player(a)
    p.set_loop(0, 4)
    p.play()
    p.advance(0.0, 0)
    wraps = cues = 0
    for i in range(40000):                                   # 1 beat a step, 4 beats a wrap: 10000 wraps
        for e in p.advance(1.0, 0):
            wraps += e["kind"] == "loop_wrap"
            cues += e["kind"] == "cue"
    assert wraps == 10000 and cues == 10000
    assert p.pos == 0.0
    q = tl.Player(a)                                          # an awkward step: 0.1 beat, 10000 wraps of 4 beats
    q.set_loop(0, 4)
    q.play()
    q.advance(0.0, 0)
    w = 0
    for _ in range(400000):
        w += sum(1 for e in q.advance(0.1, 0) if e["kind"] == "loop_wrap")
    assert w == 10000 and abs(q.pos - 0.0) < 1e-6


def test_loop_with_an_odd_step_never_drifts_in_phase():
    a = tl.Arrangement()
    p = tl.Player(a)
    p.set_loop(2, 5)
    p.play()
    p.advance(0.0, 0)
    p.seek(2)
    p.advance(0.0, 0)
    step = 0.7
    n = 30000
    for _ in range(n):
        p.advance(step, 0)
    expect = 2 + (n * step) % 3
    assert p.pos == pytest.approx(expect, abs=1e-5)


def test_events_exactly_on_the_loop_end_and_start():
    a = tl.Arrangement()
    c_end = a.add("cue", beat=4, deck=0, column=0)            # on the loop end: outside the loop, never fires
    c_in = a.add("cue", beat=2, deck=0, column=1)
    c_start = a.add("cue", beat=0, deck=0, column=2)          # on the loop start: fires on every pass
    bs = blk(a, start=4, length=2)                            # starts on the loop end: never starts
    be = blk(a, layer=2, start=1, length=3)                   # ends on the loop end: ends every pass
    p = tl.Player(a)
    p.set_loop(0, 4)
    p.play()
    evs = p.advance(0.0, 0) + p.advance(8.0, 0)
    ids = [e["id"] for e in evs]
    assert c_end not in ids and bs not in ids
    assert ids.count(c_in) == 2 and ids.count(c_start) == 3
    assert [e["kind"] for e in evs if e["id"] == be] == ["block_start", "block_end", "block_start", "block_end"]
    assert p.pos == 0.0
    assert kinds(p.advance(0.0, 0)) == []


def test_loop_validation_and_clear():
    p = tl.Player(tl.Arrangement())
    for bad in ((4, 4), (5, 4), (0, 0.1), (-1, 4), ("a", 4), (float("nan"), 4)):
        with pytest.raises(ValueError):
            p.set_loop(*bad)
    p.set_loop(2, 6)
    assert p.loop == (2.0, 6.0)
    assert p.state()["loop"] == dict(start=2.0, end=6.0)
    p.set_loop()
    assert p.loop is None and p.state()["loop"] is None


def test_loop_behind_the_playhead_is_ignored_until_it_is_ahead():
    a = tl.Arrangement()
    p = tl.Player(a)
    p.play()
    p.advance(10.0, 0)
    p.set_loop(0, 4)
    p.advance(10.0, 0)
    assert p.pos == 20.0


def test_blocks_spanning_the_loop_keep_playing_uncut():
    a = tl.Arrangement()
    b = blk(a, start=0, length=16)
    p = tl.Player(a)
    p.set_loop(4, 8)
    p.play()
    evs = p.advance(0.0, 0) + p.advance(2.0, 0)
    p.seek(5)
    p.advance(0.0, 0)
    evs = p.advance(10.0, 0)
    assert [e["kind"] for e in evs] == ["loop_wrap", "loop_wrap"]
    assert not any(e["id"] == b for e in evs)


# ------------------------------------------------------------------ hold

def hold_setup():
    a = tl.Arrangement()
    s = a.add("section", start=8, end=16, name="Drop", hold=True)
    b = blk(a, start=8, length=8)
    after = blk(a, start=16, length=4)
    return a, s, b, after


def test_hold_wraps_until_released_then_continues():
    a, s, b, after = hold_setup()
    p = tl.Player(a)
    p.seek(7)
    p.play()
    evs = p.advance(0.0, 0) + p.advance(25.0, 0)             # 7 -> 32 beats worth, held inside 8..16
    assert p.holding() and p.state()["holding"] is True and p.state()["section"] == "Drop"
    assert 8.0 <= p.pos < 16.0
    assert sum(1 for e in evs if e["kind"] == "loop_wrap" and e["reason"] == "hold") == 3
    assert not any(e["id"] == after for e in evs)
    assert evs and all(e["beat"] <= 16.0 for e in evs)
    p.release_hold()
    assert not p.holding()
    evs = p.advance(10.0, 0)
    assert ("block_start", 16.0) in kinds(evs) and ("block_end", 16.0) in kinds(evs)
    assert not any(e["kind"] == "loop_wrap" for e in evs)
    assert p.pos > 16.0 and not p.holding()


def test_hold_arms_again_after_leaving_and_reentering():
    a, s, b, after = hold_setup()
    p = tl.Player(a)
    p.seek(9)
    p.play()
    p.advance(0.0, 0)
    p.release_hold()
    p.advance(10.0, 0)
    assert p.pos == 19.0
    p.seek(9)
    p.advance(0.0, 0)
    assert p.holding()
    p.advance(20.0, 0)
    assert 8.0 <= p.pos < 16.0


def test_hold_exactly_at_the_section_end_and_release_at_the_edge():
    a, s, b, after = hold_setup()
    p = tl.Player(a)
    p.seek(14)
    p.play()
    evs = p.advance(0.0, 0) + p.advance(2.0, 0)              # lands exactly on 16
    assert p.pos == 8.0
    assert [e["kind"] for e in evs].count("loop_wrap") == 1
    assert ("block_end", 16.0) in kinds(evs) and ("block_start", 8.0) in kinds(evs)
    assert not any(e["id"] == after for e in evs)


def test_hold_and_loop_nearest_wins():
    a, s, b, after = hold_setup()
    p = tl.Player(a)
    p.set_loop(10, 12)
    p.seek(9)
    p.play()
    evs = p.advance(0.0, 0) + p.advance(5.0, 0)
    assert any(e["kind"] == "loop_wrap" and e["reason"] == "loop" for e in evs)
    assert not any(e["reason"] == "hold" for e in evs if e["kind"] == "loop_wrap")


def test_release_hold_outside_a_hold_section_does_nothing():
    a, s, b, after = hold_setup()
    p = tl.Player(a)
    p.play()
    p.release_hold()
    p.advance(30.0, 0)
    assert 8.0 <= p.pos < 16.0 and p.holding()      # the release did nothing: the section still holds


# ------------------------------------------------------------------ edits under the playhead

def test_removing_a_playing_block_ends_it():
    a = tl.Arrangement()
    b = blk(a, start=0, length=8)
    p = tl.Player(a)
    p.play()
    p.advance(2.0, 0)
    a.remove(b)
    evs = p.advance(1.0, 0)
    assert [(e["kind"], e["id"], e["followed"]) for e in evs] == [("block_end", b, False)]
    assert p.advance(10.0, 0) == []


def test_shortening_a_playing_block_ends_it_once():
    a = tl.Arrangement()
    b = blk(a, start=0, length=8)
    p = tl.Player(a)
    p.play()
    p.advance(6.0, 0)
    a.resize(b, end=4)
    evs = p.advance(1.0, 0)
    assert [e["kind"] for e in evs] == ["block_end"]
    assert p.advance(5.0, 0) == []


# ------------------------------------------------------------------ upcoming and state

def test_upcoming_lists_the_next_four_events_with_wraps():
    a = tl.Arrangement()
    for i in range(4):
        blk(a, start=i * 4.0, length=2)
    p = tl.Player(a)
    p.play()
    p.advance(0.0, 0)
    up = p.upcoming(4)
    assert [(e["kind"], e["beat"]) for e in up] == [("block_end", 2.0), ("block_start", 4.0), ("block_end", 6.0), ("block_start", 8.0)]
    p.set_loop(0, 5)
    up = p.upcoming(6)
    assert ("loop_wrap", 5.0) in [(e["kind"], e["beat"]) for e in up]
    assert [e["beat"] for e in up][:3] == [2.0, 4.0, 5.0]
    assert len(p.state()["upcoming"]) == 4


def test_state_shape():
    a = tl.Arrangement()
    a.add("section", start=0, end=8, name="Intro", hold=True)
    p = tl.Player(a)
    p.play()
    p.advance(5.5, 0)
    p.advance(0.0, 0)
    s = p.state()
    assert set(s) == {"playing", "beat", "bar", "beat_in_bar", "section", "section_id", "holding", "rec", "loop", "upcoming",
                      "suspended", "jump"}
    assert s["bar"] == 2 and s["beat_in_bar"] == 2.5 and s["section"] == "Intro" and s["holding"] is True
    json.dumps(s)


# ------------------------------------------------------------------ automation

def lane(a, pts, path="layer/0/opacity"):
    for b, v, c in pts:
        a.add("point", path=path, beat=b, value=v, curve=c)


def test_values_at_points_and_between_for_each_curve():
    a = tl.Arrangement()
    lane(a, [(0, 0.0, "linear"), (4, 1.0, "hold"), (8, 0.0, "smooth"), (12, 1.0, "linear")])
    v = lambda x: a.values_at(x)["layer/0/opacity"]  # noqa: E731
    assert v(0) == 0.0 and v(4) == 1.0 and v(8) == 0.0 and v(12) == 1.0
    assert v(2) == pytest.approx(0.5)                     # linear
    assert v(1) == pytest.approx(0.25)
    assert v(6) == pytest.approx(1.0)                     # hold keeps the left value until the next point
    assert v(7.999) == pytest.approx(1.0)
    assert v(10) == pytest.approx(0.5)                    # smoothstep midpoint
    assert v(9) == pytest.approx(0.1562, abs=1e-3)        # smoothstep at t=.25 is .15625
    assert v(-5) == 0.0 and v(99) == 1.0                  # before the first and after the last point


def test_smooth_goes_from_left_value_to_right_value():
    a = tl.Arrangement()
    lane(a, [(0, 2.0, "smooth"), (4, 6.0, "linear")])
    assert a.values_at(1)["layer/0/opacity"] == pytest.approx(2.0 + 4.0 * (3 * 0.0625 - 2 * 0.015625))


def test_two_points_on_the_same_beat_make_a_step():
    a = tl.Arrangement()
    lane(a, [(0, 0.0, "linear"), (4, 0.0, "linear"), (4, 1.0, "linear"), (8, 1.0, "linear")])
    assert a.values_at(3.999)["layer/0/opacity"] == pytest.approx(0.0, abs=1e-3)
    assert a.values_at(4)["layer/0/opacity"] == 1.0


def test_one_point_lane_and_several_lanes():
    a = tl.Arrangement()
    lane(a, [(5, 0.7, "linear")])
    lane(a, [(0, 0, "linear"), (2, 2, "linear")], path="comp/master")
    assert a.values_at(0) == {"layer/0/opacity": 0.7, "comp/master": 0.0}
    assert a.values_at(1)["comp/master"] == 1.0
    assert tl.Arrangement().values_at(3) == {}


def test_touched_suspends_a_lane_until_release():
    a = tl.Arrangement()
    lane(a, [(0, 0, "linear"), (8, 1, "linear")])
    lane(a, [(0, 0, "linear"), (8, 1, "linear")], path="comp/master")
    p = tl.Player(a)
    p.play()
    p.advance(4.0, 0)
    assert set(p.values_at()) == {"layer/0/opacity", "comp/master"}
    p.touched("layer/0/opacity", layer=1)
    assert set(p.values_at()) == {"comp/master"} and p.state()["suspended"] == ["layer/0/opacity"]
    p.advance(2.0, 0)
    assert set(p.values_at()) == {"comp/master"}
    p.release("layer/0/opacity")
    assert p.values_at()["layer/0/opacity"] == pytest.approx(6 / 8)
    p.touched("comp/master")
    p.touched("nope/x")
    assert p.suspended == {"comp/master"}
    p.release()
    assert p.suspended == set()


def test_next_block_start_on_the_layer_releases_the_lane():
    a = tl.Arrangement()
    lane(a, [(0, 0, "linear"), (16, 1, "linear")])
    blk(a, layer=1, start=8, length=4)
    blk(a, layer=2, start=4, length=4)
    p = tl.Player(a)
    p.play()
    p.advance(1.0, 0)
    p.touched("layer/0/opacity", layer=1)
    p.advance(4.0, 0)                                      # a block starts on layer 2 only
    assert "layer/0/opacity" not in p.values_at()
    p.advance(4.0, 0)                                      # the block on layer 1 starts at 8
    assert "layer/0/opacity" in p.values_at()


def test_play_clears_suspensions():
    a = tl.Arrangement()
    lane(a, [(0, 0, "linear")])
    p = tl.Player(a)
    p.touched("layer/0/opacity")
    p.play()
    assert p.suspended == set()


# ------------------------------------------------------------------ recording

def rec_player(snap=1.0):
    a = tl.Arrangement()
    p = tl.Player(a)
    p.snap = snap
    p.set_rec(True)
    p.play()
    p.advance(0.0, 0)
    return a, p


def test_record_needs_rec_and_play():
    a = tl.Arrangement()
    p = tl.Player(a)
    assert p.record_launch(1, 5, 1.0) is None and p.record_cue(0, 0, 1.0) is None and p.record_value("a/b", 1, 1) is False
    p.set_rec(True)
    assert p.record_launch(1, 5, 1.0) is None            # not playing
    p.play()
    assert p.record_launch(1, 5, 1.0) is not None
    assert a.counts()["blocks"] == 1


def test_record_launch_and_stop_quantise_to_the_grid():
    a, p = rec_player(snap=1.0)
    b = p.record_launch(1, 5, 1.2)
    assert a.get(b)["start"] == 1.0 and a.get(b)["slot"] == 5 and a.get(b)["layer"] == 1
    p.advance(6.9, 0)
    assert p.record_stop(1, 6.9) is True
    g = a.get(b)
    assert (g["start"], g["length"]) == (1.0, 6.0)
    assert p.record_stop(1, 7.0) is None                  # nothing open


def test_record_new_launch_closes_the_previous_block_on_the_layer():
    a, p = rec_player(snap=0.25)
    b1 = p.record_launch(1, 5, 0.1)
    b2 = p.record_launch(1, 6, 4.9)
    other = p.record_launch(2, 7, 4.9)
    assert (a.get(b1)["start"], a.get(b1)["length"]) == (0.0, 5.0)
    assert a.get(b2)["start"] == 5.0 and a.get(other)["layer"] == 2
    b3 = p.record_launch(1, 8, 5.05)                      # same grid line as b2: b2 had no length and is replaced
    assert a.get(b2) is None and a.get(b3)["start"] == 5.0


def test_open_recorded_blocks_are_not_played_back_while_recording():
    a, p = rec_player(snap=1.0)
    p.advance(2.0, 0)
    b = p.record_launch(1, 5, 2.0)
    evs = p.advance(10.0, 0)
    assert not any(e["id"] == b for e in evs)
    p.set_rec(False)
    assert a.get(b)["length"] >= tl.MIN_LEN and p._open == {}


def test_rec_off_and_stop_close_open_blocks_at_the_playhead():
    a, p = rec_player(snap=1.0)
    p.advance(1.0, 0)
    b = p.record_launch(1, 5, 1.0)
    p.advance(3.2, 0)
    p.stop()
    assert a.get(b)["length"] == 3.0                      # 1.0 .. 4.0 (4.2 snapped)


def test_record_cue_quantises_and_replaces_a_cue_on_the_same_beat():
    a, p = rec_player(snap=4.0)
    c1 = p.record_cue(0, 2, 5.9)
    c2 = p.record_cue(0, 3, 3.5)
    assert a.get(c1) is None and a.get(c2)["beat"] == 4.0 and a.get(c2)["column"] == 3
    assert a.counts()["cues"] == 1


def test_record_values_are_simplified_to_a_few_points():
    a, p = rec_player(snap=1.0)
    n = 600                                               # a 10 s drag at 60 fps, 120 bpm = 20 beats, a half sine
    beat = 0.0
    for i in range(n):
        beat = i / 60.0 * 2.0
        assert p.record_value("layer/0/opacity", 0.5 + 0.5 * math.sin(math.pi * i / n), beat) is True
    assert a.counts()["points"] == 0                      # still being moved
    p.flush_values(beat + 2.0)
    pts = a.to_json()["lanes"]["layer/0/opacity"]
    assert 5 <= len(pts) <= 40 and len(pts) < n / 10
    assert all(abs((x["beat"] / 0.25) - round(x["beat"] / 0.25)) < 1e-9 for x in pts)   # on the 1/4 beat grid
    assert pts[0]["beat"] == 0.0
    arr = a.values_at(10.0)["layer/0/opacity"]
    assert arr == pytest.approx(0.5 + 0.5 * math.sin(math.pi * 0.5), abs=0.03)           # the shape is kept


def test_record_values_a_straight_ramp_is_two_points_and_a_still_value_is_one():
    a, p = rec_player()
    for i in range(100):
        p.record_value("comp/master", i / 100.0, i * 0.05)
    p.record_value("comp/macro0", 0.4, 1.0)
    p.flush_values(0, force=True)
    assert len(a.to_json()["lanes"]["comp/master"]) == 2
    one = a.to_json()["lanes"]["comp/macro0"]
    assert len(one) == 1 and one[0]["value"] == 0.4


def test_record_values_coarse_snap_does_not_crush_the_curve():
    a, p = rec_player(snap=4.0)
    for i in range(200):
        p.record_value("comp/master", 0.5 + 0.5 * math.sin(i / 20.0), i * 0.05)
    p.flush_values(0, force=True)
    assert len(a.to_json()["lanes"]["comp/master"]) > 3   # not snapped to bars: the grid for automation is at most 1/4 beat


def test_record_values_overwrite_what_the_take_covers_and_keep_the_rest():
    a, p = rec_player()
    for b, v in ((0, 0.1), (2, 0.2), (6, 0.6), (10, 1.0)):
        a.add("point", path="comp/master", beat=b, value=v)
    for i in range(41):
        p.record_value("comp/master", 0.9, 1.0 + i * 0.1)   # beats 1..5
    p.flush_values(0, force=True)
    pts = [(x["beat"], x["value"]) for x in a.to_json()["lanes"]["comp/master"]]
    assert pts[0] == (0.0, 0.1) and pts[-1] == (10.0, 1.0)
    assert (2.0, 0.2) not in pts
    assert (6.0, 0.6) in pts


def test_record_value_flushes_by_itself_after_a_gap_and_on_wrap_back():
    a, p = rec_player()
    p.record_value("comp/master", 0.3, 1.0)
    p.record_value("comp/master", 0.5, 2.0)
    p.flush_values(2.5)
    assert a.counts()["points"] == 0
    p.flush_values(3.1)
    assert a.counts()["points"] >= 2
    p.record_value("comp/macro1", 0.3, 5.0)
    p.record_value("comp/macro1", 0.9, 1.0)               # time went backwards: the first take is finished
    assert [x["value"] for x in a.to_json()["lanes"]["comp/macro1"]] == [0.3]


def test_record_value_rejects_bad_input_without_raising():
    a, p = rec_player()
    assert p.record_value("bad path", 1, 1) is False and p.last_error
    assert p.record_value("a/b", float("nan"), 1) is False
    assert p.record_value("a/b", 1, -4) is False
    assert a.counts()["points"] == 0


def test_recorded_jam_plays_back_the_same():
    a, p = rec_player(snap=1.0)
    p.advance(1.0, 0)
    b1 = p.record_launch(1, 5, 1.0)
    p.advance(3.0, 0)
    p.record_launch(1, 6, 4.0)
    p.record_cue(0, 2, 4.0)
    for i in range(41):
        p.record_value("layer/0/opacity", i / 40.0, 4.0 + i * 0.1)
    p.advance(4.0, 0)
    p.record_stop(1, 8.0)
    p.stop()
    played = tl.Player(a)
    played.play()
    evs = played.advance(0.0, 0) + played.advance(12.0, 0)
    got = [(e["kind"], e["beat"], e.get("slot"), e.get("column")) for e in evs]
    assert got == [("block_start", 1.0, 5, None), ("block_end", 4.0, None, None), ("block_start", 4.0, 6, None),
                   ("cue", 4.0, None, 2), ("block_end", 8.0, None, None)]
    played.seek(6.0)
    assert 0.0 <= played.values_at()["layer/0/opacity"] <= 1.0
    assert a.undo()                                       # recorded edits are in the undo stack
