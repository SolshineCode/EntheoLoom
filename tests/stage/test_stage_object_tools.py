"""The object commands for shapes, faces, edges and finding an object in a scan (stage.mapping.objects). No GL, no scan."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import meshes, shapes  # noqa: E402
from stage.mapping import objects as OB, objmatch, outputs as O, pose as P  # noqa: E402
from test_stage_pose import projector  # noqa: E402

BOX = "model:box_300x200x150"
DATA = shapes.glb("box")
ABOUT = dict(meshes.model_points(meshes.load_glb(DATA), meshes.glb_landmarks(DATA)), **meshes._about(meshes.load_glb(DATA), meshes.glb_extras(DATA)))
TRUE = projector((0.62, 0.48, 0.66), 5.0, (640.0, 400.0))[0]


@pytest.fixture()
def store(tmp_path):
    st = O.MappingStore(tmp_path / "mapping.json", now=lambda: 0.0)
    st.attach_output(None, (1280, 800))
    st.objcal.points_of = lambda m: ABOUT if m == BOX else None
    st.objcal.models_dir = tmp_path / "models"
    return st


def do(st, op, **kw):
    return st.object_command(dict(kw, cmd="objcal", op=op))


def placed(st):
    do(st, "begin", model=BOX)
    for p in ABOUT["points"][:14]:
        if len(st.objcal.session.points) < 8:
            x, y = P.project(TRUE, [p])[0]
            do(st, "point_add", p=p, x=float(x), y=float(y))
    do(st, "solve")


def test_edges_are_laid_moved_and_saved_with_the_object(store):
    placed(store)
    a, b = ABOUT["edges"][0]
    do(store, "edge_add", a=a, b=b)
    e = store.objcal.session.edges[0]
    assert np.abs(np.array(e[6:]).reshape(2, 2) - P.project(TRUE, [a, b])).max() < 0.5, "it starts where the fit has it"
    do(store, "edge_nudge", i=0, dx=2, dy=-1)
    do(store, "edge_move", i=0, x1=100, y1=100, x2=300, y2=120)
    do(store, "edge_del", i=0)
    do(store, "edge_add", a=a, b=b)
    do(store, "accept")
    saved = store.output().set.extra["objects"][BOX]
    assert len(saved["edges"]) == 1 and OB.clean_object(json.loads(json.dumps(saved))) == saved
    do(store, "begin", model=BOX)
    s = store.objcal.session
    assert len(s.edges) == 1 and s.start == saved["p"]
    for bad in (dict(op="edge_del", i=5), dict(op="edge_move", i=0, x1=1, y1=1, x2=1, y2=1.5), dict(op="edge_add", a=a, b=a), dict(op="edge_add", a=a), dict(op="edge_nudge", i=0, dx="x", dy=0)):
        with pytest.raises(ValueError):
            store.object_command(dict(bad, cmd="objcal"))


def test_a_calibration_that_slipped_is_put_right_with_edges_alone(store):
    placed(store)
    do(store, "accept")
    k, r, t = P.decompose(TRUE)
    moved = P.compose(k, P._exp(np.radians([1.0, 2.0, -1.0])) @ r, t + [0.05, -0.04, 0.1])      # the box was put back a little off
    do(store, "begin", model=BOX)
    while store.objcal.session.points:
        do(store, "point_del", i=0)
    for a, b in ABOUT["edges"][:8]:
        q = P.project(moved, [a, b])
        do(store, "edge_add", a=a, b=b, x1=float(q[0, 0]), y1=float(q[0, 1]), x2=float(q[1, 0]), y2=float(q[1, 1]))
    do(store, "accept")
    got = store.output().set.extra["objects"][BOX]
    assert not got["points"] and np.abs(P.project(got["p"], ABOUT["points"][:8]) - P.project(moved, ABOUT["points"][:8])).max() < 0.5


def test_the_lines_say_which_can_be_seen(store):
    placed(store)
    rows = store.objcal._lines(store.objcal.session)
    assert len(rows) == 12 and sum(r[5] for r in rows) == 9 and [r[5] for r in rows] == [1] * 9 + [0] * 3
    aid = store.objcal.aid()
    assert len(aid["lines"]) == 9 and aid["placed"] == []
    store.publish(force=True)
    assert len(json.loads(store.api()[1])["objcal"]["lines"]) == 12


def test_a_match_brings_ordinary_points_and_saves_nothing_by_itself(store, monkeypatch):
    store.objcal.scan_of, store.objcal.mesh_of = (lambda: (dict(size=(1280, 800)), None)), lambda m: meshes.load_glb(DATA).positions
    monkeypatch.setattr(objmatch, "match", lambda scan, pos, lens, bend: dict(p=TRUE.ravel().tolist(), off=0.2, share=0.98, other=None, doubt=False))
    do(store, "begin", model=BOX)
    do(store, "auto")
    s = store.objcal.session
    assert len(s.points) == 10 and "Found it" in s.look and "Check it on the real object" in s.look and not store.output().set.extra["objects"]
    do(store, "point_nudge", i=0, dx=0.0, dy=0.3)
    do(store, "accept")
    assert np.abs(P.project(store.output().set.extra["objects"][BOX]["p"], ABOUT["points"][:8]) - P.project(TRUE, ABOUT["points"][:8])).max() < 1.0


def test_a_match_that_fails_leaves_the_points_alone_and_says_why(store, monkeypatch):
    placed(store)
    before = [list(p) for p in store.objcal.session.points]
    with pytest.raises(ValueError, match="no wall scan"):
        do(store, "auto")

    def no(*a):
        raise objmatch.NoMatch("nothing stands off the wall in this scan")
    store.objcal.scan_of, store.objcal.mesh_of = (lambda: (dict(size=(1280, 800)), None)), lambda m: np.zeros((3, 3))
    monkeypatch.setattr(objmatch, "match", no)
    do(store, "auto")
    assert store.objcal.session.points == before and "nothing stands off" in store.objcal.session.look and store.objcal.session.looking is None
    store.objcal.busy = lambda: "the timeline is playing"
    with pytest.raises(ValueError, match="timeline is playing"):
        do(store, "auto")


def test_an_answer_for_a_closed_session_is_dropped(store, monkeypatch):
    jobs = []
    store._post = jobs.append
    store.objcal.scan_of, store.objcal.mesh_of = (lambda: (dict(size=(1280, 800)), None)), lambda m: meshes.load_glb(DATA).positions
    monkeypatch.setattr(objmatch, "match", lambda *a: dict(p=TRUE.ravel().tolist(), off=0.2, share=0.98, other=None, doubt=False))
    do(store, "begin", model=BOX)
    do(store, "auto")
    with pytest.raises(ValueError, match="still looking"):
        do(store, "auto")
    do(store, "cancel")
    do(store, "begin", model=BOX)
    jobs.pop(0)()
    store.objcal.tick(0.0)
    assert store.objcal.session.points == [] and store.objcal.session.look == ""


def test_faces_are_saved_with_the_room_and_undone(store, tmp_path):
    do(store, "face", model=BOX, faces=[0, 4], show="colour", color=[1, 0, 0])
    do(store, "face", model=BOX, bright=0.5, g="slide")
    do(store, "face", model=BOX, bright=0.25, g="slide")
    w = store.objcal.wrap_for(BOX)
    assert len(w) == 6 and w["4"] == dict(show="colour", color=[1.0, 0.0, 0.0], bright=0.25)
    assert store.flush()
    assert O.MappingStore(tmp_path / "mapping.json").objcal.wrap_for(BOX) == w
    store.command(dict(cmd="surf", op="undo"))
    assert store.objcal.wrap_for(BOX) == {k: dict(show="colour", color=[1.0, 0.0, 0.0]) for k in ("0", "4")}, "a slide is one step"
    do(store, "face", model=BOX, reset=True)
    assert store.objcal.wrap_for(BOX) == {} and "wraps" not in store.output().to_dict(), "a room without faces is saved as it always was"
    for bad in (dict(model=BOX), dict(model=BOX, faces=[99], turn=1), dict(model="box", turn=1), dict(model=BOX, show="x"), dict(model="model:unread", turn=1)):
        with pytest.raises(ValueError):
            do(store, "face", **bad)


def test_a_file_with_broken_faces_keeps_the_rest():
    got, notes = OB.clean_extra(dict(objects={}, lens=None, wraps={BOX: {"0": dict(turn=1)}, "model:b": {"0": dict(turn=9)}, "nope": {}}))
    assert got["wraps"] == {BOX: {"0": dict(turn=1)}} and len(notes) == 2
    assert "wraps" not in OB.clean_extra(dict(wraps=3))[0]


def test_a_shape_is_made_as_a_file_that_loads(store, tmp_path):
    do(store, "make", kind="stairs", dims=dict(steps=4))
    m = store.objcal.made
    f = meshes.path_of(tmp_path / "models", m["model"])
    assert m["note"] == "" and meshes.load_glb(f).triangles > 20 and not list((tmp_path / "models").glob(".*"))
    assert store.objcal.packet()["made"]["model"] == m["model"]
    with pytest.raises(ValueError):
        do(store, "make", kind="pyramid")
    store.objcal.models_dir = tmp_path / "models" / f.name        # a file is in the way
    do(store, "make", kind="box")
    assert store.objcal.made["model"] is None and "could not be saved" in store.objcal.made["note"]


def test_an_agent_may_not_make_find_or_dress(store):
    from stage.mcp_server import StageError
    import stage.mcp_server as M
    fn = next(v for v in vars(M).values() if isinstance(v, type) and hasattr(v, "_objcal")).__dict__["_objcal"]
    fn = getattr(fn, "__func__", fn)

    class Granted:
        allow_mapping, name = True, "x"
    for op in (dict(op="make", kind="box"), dict(op="auto"), dict(op="face", model=BOX, turn=1)):
        with pytest.raises(StageError, match="operator"):
            fn(Granted, dict(op, cmd="objcal"))
    assert fn(Granted, dict(cmd="objcal", op="accept"))["op"] == "accept"
