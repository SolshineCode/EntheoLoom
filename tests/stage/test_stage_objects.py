"""stage.mapping.objects without a GPU: the `objcal` commands, a calibration session, what is saved in the venue's
mapping.json, undo, and what the panel is told. The projector is the synthetic one of test_stage_pose."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage.mapping import objects as J  # noqa: E402
from stage.mapping import outputs as O  # noqa: E402
from stage.mapping import surfaces as S  # noqa: E402
from test_stage_pose import CX, CY, F, HALF, SIZE, holdout, marked_box, project, projector, seen_corners  # noqa: E402

BOX = "model:box"


def cmd(op, **kw):
    return J.validate_cmd(dict(kw, cmd="objcal", op=op))


def store(tmp_path=None, **kw):
    c = [100.0]
    st = O.MappingStore(None if tmp_path is None else tmp_path / "mapping.json", now=lambda: c[0], **kw)
    st.attach_output(None, SIZE)
    st.objcal.wall = lambda: 1797000000.0
    return st, c


def oc(st, op, **kw):
    return st.object_command(dict(kw, cmd="objcal", op=op))


def place(st, c, pts, p, noise=None):
    """What the operator does: add each point, then put its crosshair on the real spot."""
    px = project(p, pts) + (0 if noise is None else noise)
    for i, (q, u) in enumerate(zip(pts, px)):
        oc(st, "point_add", p=[float(v) for v in q])
        oc(st, "point_move", i=i, x=float(u[0]), y=float(u[1]))
    c[0] += 1.0
    st.tick()
    return px


# ------------------------------------------------------------------ validation

def test_every_op_is_validated_and_unknown_fields_are_dropped():
    assert cmd("begin", model=BOX, junk=1) == dict(cmd="objcal", op="begin", model=BOX)
    assert cmd("begin", model=BOX, output=2)["output"] == 2
    assert cmd("point_add", p=[0.1, -0.2, 0.3], extra="x") == dict(cmd="objcal", op="point_add", p=[0.1, -0.2, 0.3])
    assert cmd("point_add", vertex=7, x=10, y=20.5) == dict(cmd="objcal", op="point_add", vertex=7, x=10.0, y=20.5)
    assert cmd("point_move", i=3, x=1.5, y=2) == dict(cmd="objcal", op="point_move", i=3, x=1.5, y=2.0)
    assert cmd("point_nudge", i=0, dx=0.1, dy=-1, g="k1") == dict(cmd="objcal", op="point_nudge", i=0, dx=0.1, dy=-1.0, g="k1")
    assert cmd("point_select", i=31)["i"] == 31 and cmd("point_del", i=0)["i"] == 0
    assert cmd("solve") == dict(cmd="objcal", op="solve", mode="auto") and cmd("solve", mode="free")["mode"] == "free"
    assert cmd("accept") == dict(cmd="objcal", op="accept", keep_lens=True)
    assert cmd("accept", keep_lens=False)["keep_lens"] is False
    assert cmd("cancel", model="x") == dict(cmd="objcal", op="cancel")
    assert cmd("remove", model=BOX) == dict(cmd="objcal", op="remove", model=BOX)
    assert cmd("lens_clear", output=1) == dict(cmd="objcal", op="lens_clear", output=1)


@pytest.mark.parametrize("bad, why", [
    (dict(op="banana"), "op"), (dict(op="begin"), "model"), (dict(op="begin", model="cube"), "model"),
    (dict(op="begin", model="model:../x"), "model"), (dict(op="begin", model=BOX, output=99), "output"),
    (dict(op="point_add"), "p"), (dict(op="point_add", p=[1, 2]), "p"), (dict(op="point_add", p=[1, 2, "a"]), "p"),
    (dict(op="point_add", p=[0, 0, float("nan")]), "finite"), (dict(op="point_add", p=[0, 0, 0], vertex=1), "p"),
    (dict(op="point_add", vertex=-1), "vertex"), (dict(op="point_add", vertex=True), "vertex"),
    (dict(op="point_add", p=[0, 0, 0], x=5), "x"), (dict(op="point_move", i=0, x=1), "y"),
    (dict(op="point_move", i=32, x=1, y=1), "i"), (dict(op="point_nudge", i=0, dx=float("inf"), dy=0), "finite"),
    (dict(op="point_nudge", i=0, dx=1, dy=1, g="x" * 30), "g"), (dict(op="point_select"), "i"),
    (dict(op="solve", mode="best"), "mode"), (dict(op="accept", keep_lens=1), "keep_lens"),
    (dict(op="remove"), "model"),
])
def test_bad_commands_are_refused_with_the_reason(bad, why):
    with pytest.raises(ValueError) as e:
        J.validate_cmd(dict(bad, cmd="objcal"))
    assert why in str(e.value)


def test_numbers_are_clamped_as_surf_clamps_them():
    assert cmd("point_add", p=[99, -99, 0.5])["p"] == [J.MODEL_REACH, -J.MODEL_REACH, 0.5]
    assert cmd("point_move", i=0, x=1e9, y=-1e9)["x"] == S.BIG
    st, c = store()
    oc(st, "begin", model=BOX)
    oc(st, "point_add", p=[0, 0, 0])
    oc(st, "point_move", i=0, x=1e9, y=-1e9)                   # half a frame outside the output, the same overscan
    assert st.objcal.session.points[0][3:] == [1.5 * SIZE[0], -0.5 * SIZE[1]]
    oc(st, "point_nudge", i=0, dx=-1e9, dy=1e9)
    assert st.objcal.session.points[0][3:] == [-0.5 * SIZE[0], 1.5 * SIZE[1]]


# ------------------------------------------------------------------ a session

def test_a_session_from_begin_to_accept(tmp_path):
    st, c = store(tmp_path)
    p, _, _ = projector()
    pts = seen_corners()
    assert st.packet()["objects"] == dict(session=None, poses=[])
    oc(st, "begin", model=BOX)
    s = st.packet()["objects"]["session"]
    assert s["model"] == BOX and s["points"] == [] and s["fit"] is None and "add 6 more points" in s["note"]
    oc(st, "point_add", p=list(pts[0]))
    assert st.objcal.session.points[0][3:] == [SIZE[0] / 2, SIZE[1] / 2]        # the crosshair starts in the middle
    assert st.objcal.session.selected == 0
    oc(st, "point_del", i=0)
    truth = place(st, c, pts[:5], p)
    s = st.packet()["objects"]["session"]
    assert s["fit"] is None and "add 1 more point" in s["note"] and len(s["points"]) == 5
    oc(st, "point_add", p=list(pts[5]))
    oc(st, "point_move", i=5, x=float(project(p, pts[5:6])[0][0]), y=float(project(p, pts[5:6])[0][1]))
    assert st.packet()["objects"]["session"]["pending"] is True
    c[0] += 1.0
    st.tick()                                                  # the solve appears by itself at the sixth point
    s = st.packet()["objects"]["session"]
    assert s["fit"] == "lens" and s["pending"] is False and s["rms"] < 1e-3 and s["note"] == ""
    oc(st, "point_add", p=list(pts[6]))                        # from now on the crosshair starts where the fit says
    want = project(p, pts[6:7])[0]
    assert np.allclose(st.objcal.session.points[6][3:], want, atol=0.05)
    c[0] += 1.0
    st.tick()
    s = st.packet()["objects"]["session"]
    assert s["loo"]["median"] is not None and s["loo"]["median"] < 1e-2 and s["loo"]["max"] < 1e-2
    full = st.api_dict()["objcal"]
    assert len(full["loo"]["each"]) == 7 and len(full["residuals"]) == 7 and full["points"][6][:3] == list(pts[6])
    assert oc(st, "accept") is True
    assert st.objcal.session is None
    o = st.output()
    obj = o.set.extra["objects"][BOX]
    assert set(obj) == {"points", "p", "lens", "fit", "loo", "rms", "size", "when", "stamp"}
    assert obj["fit"] == "lens" and obj["size"] == list(SIZE) and len(obj["points"]) == 7 and len(obj["p"]) == 12
    assert set(obj["loo"]) == {"median", "max"} and obj["when"].startswith("20")
    assert abs(o.set.extra["lens"]["f"] - F) / F < 0.005 and o.set.extra["lens"]["size"] == list(SIZE)
    assert np.abs(project(obj["p"], holdout()) - project(p, holdout())).max() < 0.01
    # saved, and read again
    c[0] += 10.0
    st.tick()
    raw = json.loads((tmp_path / "mapping.json").read_text())
    assert raw["version"] == 1 and raw["outputs"][0]["objects"][BOX]["fit"] == "lens" and raw["outputs"][0]["lens"]["f"] > 0
    again = O.MappingStore(tmp_path / "mapping.json")
    assert again.output().set.extra == o.set.extra
    assert again.packet()["objects"]["poses"][0]["model"] == BOX


def test_the_pose_a_draw_gets():
    st, c = store()
    p, _, _ = projector()
    assert st.objcal.pose_for(BOX) is None
    oc(st, "begin", model=BOX)
    place(st, c, seen_corners(), p)
    assert st.objcal.pose_for(BOX) is None                     # not before it is accepted
    oc(st, "accept")
    got = st.objcal.pose_for(BOX)
    assert set(got) == {"p", "size", "rev"} and got["size"] == list(SIZE) and len(got["p"]) == 12
    assert st.objcal.pose_for("model:other") is None and st.objcal.pose_for(BOX, output=0) == got
    rev = got["rev"]
    oc(st, "begin", model=BOX)                                 # calibrating again starts from the saved points
    assert len(st.objcal.session.points) == 7
    oc(st, "point_nudge", i=0, dx=3.0, dy=0.0)
    assert st.objcal.pose_for(BOX)["rev"] == rev               # the saved pose stays until the new one is accepted
    oc(st, "accept")
    assert st.objcal.pose_for(BOX)["rev"] != rev


def test_accept_and_remove_are_one_undo_step_each_and_session_edits_are_none():
    st, c = store()
    p, _, _ = projector()
    st.command({"cmd": "surf", "op": "add"})
    o = st.output()
    assert len(o.set._undo) == 1
    oc(st, "begin", model=BOX)
    place(st, c, seen_corners(), p)
    oc(st, "point_nudge", i=0, dx=0.1, dy=0.0, g="a")
    oc(st, "point_select", i=2)
    oc(st, "cancel")
    assert len(o.set._undo) == 1 and st.packet()["undo"] == 1
    oc(st, "begin", model=BOX)
    place(st, c, seen_corners(), p)
    oc(st, "accept")
    assert len(o.set._undo) == 2 and BOX in o.set.extra["objects"]
    st.command({"cmd": "surf", "op": "undo"})                  # the mapping view's own undo takes the pose back...
    assert o.set.extra.get("objects", {}) == {} and o.set.extra.get("lens") is None and len(o.set.surfaces) == 1
    st.command({"cmd": "surf", "op": "redo"})                  # ...and gives it again, the lens with it
    assert BOX in o.set.extra["objects"] and o.set.extra["lens"] is not None
    oc(st, "remove", model=BOX)
    assert len(o.set._undo) == 3 and BOX not in o.set.extra["objects"] and o.set.extra["lens"] is not None
    st.command({"cmd": "surf", "op": "undo"})
    assert BOX in o.set.extra["objects"]
    st.command({"cmd": "surf", "op": "undo"})                  # a surface edit before it leaves the pose alone
    st.command({"cmd": "surf", "op": "redo"})
    oc(st, "lens_clear")
    assert o.set.extra["lens"] is None and BOX in o.set.extra["objects"]
    with pytest.raises(ValueError, match="no saved"):
        oc(st, "remove", model="model:other")
    with pytest.raises(ValueError, match="no lens"):
        oc(st, "lens_clear")


def test_a_second_object_solves_from_four_points_with_the_saved_lens():
    st, c = store()
    p, _, _ = projector()
    oc(st, "begin", model=BOX)
    place(st, c, seen_corners(), p)
    oc(st, "accept")
    p2, _, _ = projector((-0.2, 0.5, 0.9), 14.0, (500.0, 300.0))            # another object, elsewhere, same projector
    face = np.array([[HALF[0], a * HALF[1], b * HALF[2]] for a, b in ((-1, -1), (-1, 1), (1, -1), (1, 1))])
    oc(st, "begin", model="model:bust")
    place(st, c, face, p2)
    s = st.packet()["objects"]["session"]
    assert s["fit"] == "pose" and s["rms"] < 1e-2
    oc(st, "accept")
    ex = st.output().set.extra
    assert ex["objects"]["model:bust"]["fit"] == "pose" and abs(ex["lens"]["f"] - F) / F < 0.005
    assert np.abs(project(ex["objects"]["model:bust"]["p"], holdout()) - project(p2, holdout())).max() < 0.05
    assert [x["model"] for x in st.packet()["objects"]["poses"]] == [BOX, "model:bust"]


def test_refusals_and_notes():
    st, c = store()
    p, _, _ = projector()
    for op, kw in (("point_add", dict(p=[0, 0, 0])), ("point_move", dict(i=0, x=1, y=1)), ("solve", {}), ("accept", {}),
                   ("cancel", {})):
        with pytest.raises(ValueError, match="no calibration"):
            oc(st, op, **kw)
    oc(st, "begin", model=BOX)
    with pytest.raises(ValueError, match="no point 1"):
        oc(st, "point_move", i=0, x=1, y=1)
    with pytest.raises(ValueError, match="add 6 more points"):
        oc(st, "accept")
    with pytest.raises(ValueError, match="vertex"):
        oc(st, "point_add", vertex=3)                          # nobody told this store about the model's points
    face = np.array([[HALF[0], a * HALF[1], b * HALF[2]] for a, b in
                     ((-1, -1), (-1, 1), (1, -1), (1, 1), (0, 0), (0.5, -0.2))])
    place(st, c, face, p)
    s = st.packet()["objects"]["session"]
    assert s["fit"] is None and "one face" in s["note"]
    with pytest.raises(ValueError, match="one face"):
        oc(st, "solve")
    with pytest.raises(ValueError, match="one face"):
        oc(st, "accept")
    for _ in range(J.MAX_POINTS - 6):
        oc(st, "point_add", p=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="at most 32"):
        oc(st, "point_add", p=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="no output 5"):
        oc(st, "begin", model=BOX, output=5)
    assert st.objcal.session is not None and st.objcal.session.model == BOX      # a refused begin leaves the session


def test_vertices_and_ghosts_come_from_the_models_points():
    st, c = store()
    p, _, _ = projector()
    pts = np.vstack([seen_corners(), holdout()[:6]])
    st.objcal.points_of = lambda model: dict(points=pts.tolist(), landmarks=13) if model == BOX else None
    oc(st, "begin", model=BOX)
    for i in range(7):
        oc(st, "point_add", vertex=i)
        u = project(p, pts[i:i + 1])[0]
        oc(st, "point_move", i=i, x=float(u[0]), y=float(u[1]))
    c[0] += 1
    st.tick()
    aid = st.objcal.aid()
    assert aid["size"] == list(SIZE) and aid["selected"] == 6 and len(aid["points"]) == 7
    assert np.allclose(aid["ghosts"], project(p, pts[7:13]), atol=0.05)          # where the fit puts the unused landmarks
    with pytest.raises(ValueError, match="vertex"):
        oc(st, "point_add", vertex=500)
    oc(st, "cancel")
    assert st.objcal.aid() is None
    oc(st, "begin", model="model:unknown")
    with pytest.raises(ValueError, match="vertex"):
        oc(st, "point_add", vertex=0)


def test_solving_does_not_run_on_every_nudge():
    jobs = []
    st, c = store(post=jobs.append)
    p, _, _ = projector()
    oc(st, "begin", model=BOX)
    px = project(p, seen_corners())
    for i, (q, u) in enumerate(zip(seen_corners(), px)):
        oc(st, "point_add", p=list(q))
        oc(st, "point_move", i=i, x=float(u[0]), y=float(u[1]))
    for k in range(20):                                        # a key held down
        oc(st, "point_nudge", i=0, dx=0.1, dy=0.0, g="run")
        c[0] += 0.03
        st.tick()
    assert jobs == [] and st.packet()["objects"]["session"]["pending"] is True
    c[0] += J.SOLVE_QUIET_S
    st.tick()
    assert len(jobs) == 1                                      # once, on the worker, when the hands are still
    oc(st, "point_nudge", i=0, dx=-2.0, dy=0.0, g="run2")      # an edit while it runs: its answer is out of date
    jobs.pop()()
    st.tick()
    assert st.packet()["objects"]["session"]["fit"] is None or st.packet()["objects"]["session"]["pending"] is True
    c[0] += 1.0
    st.tick()
    jobs.pop()()
    st.tick()
    s = st.packet()["objects"]["session"]
    assert s["pending"] is False and s["fit"] == "lens" and abs(s["rms"]) < 1.0


# ------------------------------------------------------------------ the file

def test_an_old_file_without_the_keys_loads(tmp_path):
    f = tmp_path / "mapping.json"
    f.write_text(json.dumps(dict(version=1, outputs=[dict(name="main", size=[1280, 800], surfaces=[S.new_surface(1, (1280, 800))])])))
    st = O.MappingStore(f)
    assert st.status == "loaded" and len(st.output().set.surfaces) == 1 and not st.backup_first
    assert st.output().set.extra == dict(objects={}, lens=None)
    assert st.file_dict()["outputs"][0]["objects"] == {} and st.file_dict()["outputs"][0]["lens"] is None


def test_a_corrupt_object_is_dropped_with_a_note_and_the_surfaces_survive(tmp_path):
    st, c = store(tmp_path)
    p, _, _ = projector()
    st.command({"cmd": "surf", "op": "add"})
    oc(st, "begin", model=BOX)
    place(st, c, seen_corners(), p)
    oc(st, "accept")
    raw = st.file_dict()
    good = raw["outputs"][0]["objects"][BOX]
    raw["outputs"][0]["objects"].update({
        "model:short": dict(good, p=[1.0, 2.0]), "model:nan": dict(good, points=[[0, 0, 0, "x", 1]]),
        "not a model": good, "model:size": dict(good, size=[0, 800]), "model:fit": dict(good, fit="magic"), "model:list": [1, 2]})
    raw["outputs"][0]["lens"] = dict(f="wide", cx=1, cy=2, size=[1280, 800])
    f = tmp_path / "mapping.json"
    f.write_text(json.dumps(raw))
    lines = []
    again = O.MappingStore(f, log=lines.append)
    ex = again.output().set.extra
    assert list(ex["objects"]) == [BOX] and ex["lens"] is None and len(again.output().set.surfaces) == 1
    assert again.status == "loaded" and again.backup_first          # the file held more than could be used: kept aside
    text = " ".join(lines)
    assert all(n in text for n in ("model:short", "model:nan", "model:size", "model:fit", "model:list", "lens"))
    raw["outputs"][0]["objects"] = "nonsense"
    f.write_text(json.dumps(raw))
    assert O.MappingStore(f).output().set.extra["objects"] == {}


# ------------------------------------------------------------------ what the panel is told

def test_the_packet_stays_small_and_the_api_carries_the_points():
    """Under 2 kB with everything full: 8 saved objects (names of 20 letters), a session of 32 points, a note."""
    st, c = store()
    p, _, _ = projector()
    for k in range(J.MAX_OBJECTS):
        oc(st, "begin", model="model:" + "box_300x200x150_n%02d" % k)
        place(st, c, marked_box(), p)
        oc(st, "accept")
    with pytest.raises(ValueError, match="at most 8"):
        oc(st, "begin", model="model:one_too_many")
    oc(st, "begin", model="model:box_300x200x150_n00")
    rng = np.random.default_rng(0)
    for i in range(J.MAX_POINTS - 10):
        oc(st, "point_add", p=list(rng.uniform(-0.7, 0.7, 3)))
        oc(st, "point_move", i=10 + i, x=float(rng.uniform(0, 1280)), y=float(rng.uniform(0, 800)))
    c[0] += 1
    st.tick()
    ob = st.packet()["objects"]
    assert len(json.dumps(ob)) < 2000, len(json.dumps(ob))
    assert len(ob["poses"]) == 8 and set(ob["poses"][0]) == {"model", "fit", "loo", "when", "exact", "changed"}
    assert len(ob["session"]["points"]) == 32 and all(len(q) == 2 for q in ob["session"]["points"])
    api = st.api_dict()
    assert len(api["objcal"]["points"]) == 32 and all(len(q) == 5 for q in api["objcal"]["points"])
    assert len(api["outputs"][0]["objects"]) == 8 and len(api["outputs"][0]["objects"]["model:box_300x200x150_n03"]["points"]) == 10
    assert api["outputs"][0]["lens"]["f"] > 0 and api["limits"]["objects"] == dict(max_points=32, max_objects=8)
    json.dumps(api, allow_nan=False)
    oc(st, "cancel")
    assert st.packet()["objects"]["session"] is None and st.api_dict()["objcal"] is None


def test_exact_says_when_the_picture_is_moved_after_the_draw():
    st, c = store()
    p, _, _ = projector()
    oc(st, "begin", model=BOX)
    place(st, c, seen_corners(), p)
    oc(st, "accept")

    def exact():
        ob = st.packet()["objects"]
        return ob["poses"][0]["exact"], ob.get("why", "")
    assert exact() == (True, "")
    st.command({"cmd": "surf", "op": "add"})                   # a small quad: the picture is warped after the render
    assert exact()[0] is False and "surface" in exact()[1]
    st.command({"cmd": "surf", "op": "reset", "id": 1})        # one full-frame surface showing the whole picture
    assert exact() == (True, "")
    st.command({"cmd": "surf", "op": "set", "id": 1, "src": "rect", "rect": [0, 0, 0.5, 1]})
    assert exact()[0] is False
    st.command({"cmd": "surf", "op": "undo"})
    st.command({"cmd": "surf", "op": "add"})
    assert exact()[0] is False                                 # two surfaces
    st.command({"cmd": "surf", "op": "clear"})
    assert exact() == (True, "")
    st.attach_output(None, (1280, 720))                        # the window is another shape than the calibration
    assert exact()[0] is False and "shape" in exact()[1]
    st.attach_output(None, (640, 400))                         # the same shape at another size is fine
    assert exact() == (True, "")
    st.attach_output(None, (640, 402))                         # within half a percent
    assert exact() == (True, "")
    st.attach_window(0, (1280, 800))
    st.attach_window(1, (1280, 800))
    assert exact()[0] is False and "window" in exact()[1]


# ------------------------------------------------------------------ review of 2026-12-14

def test_removing_the_sessions_output_ends_the_session_and_an_earlier_one_moves_it():
    st, c = store()
    st.ensure_outputs(3)
    oc(st, "begin", model=BOX, output=2)
    oc(st, "point_add", p=[0.1, 0.2, 0.3])
    kept = st.outputs[2]
    assert st.remove_output(1)
    assert st.objcal.session.output == 1 and st.outputs[1] is kept       # the crosshairs stay on their own output
    assert st.objcal.aid()["output"] == 1
    assert st.remove_output(1)
    assert st.objcal.session is None and st.objcal.aid() is None
    st.tick(200.0)
    assert st.packet()["objects"]["session"] is None


def test_a_session_whose_output_is_gone_ends_quietly():
    st, c = store()
    st.ensure_outputs(2)
    oc(st, "begin", model=BOX, output=1)
    oc(st, "point_add", p=[0.1, 0.2, 0.3])
    st.outputs.pop(1)                                           # however it went: nothing here may raise
    assert st.objcal.aid() is None and st.objcal.session is None
    oc(st, "begin", model=BOX, output=0)
    st.objcal.session.output = 5
    c[0] += 1.0
    st.tick()
    assert st.objcal.session is None
    oc(st, "begin", model=BOX, output=0)
    st.objcal.session.output = 5
    assert st.objcal.api_session() is None and st.packet()["objects"]["session"] is None


def _worker_session(pts=None, noise=None):
    jobs = []
    st, c = store(post=jobs.append)
    p, _, _ = projector()
    oc(st, "begin", model=BOX)
    place(st, c, seen_corners() if pts is None else pts, p, noise)
    return st, c, jobs


def test_solve_and_accept_solve_on_the_worker(monkeypatch):
    st, c, jobs = _worker_session()
    jobs.pop()()
    st.tick()
    assert st.packet()["objects"]["session"]["fit"] == "lens"
    calls, real = [], J._pose.solve
    monkeypatch.setattr(J._pose, "solve", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert oc(st, "solve", mode="free") is True
    assert calls == [] and st.packet()["objects"]["session"]["pending"] is True
    st.tick()
    assert calls == [] and len(jobs) == 1                      # at once, no quiet time, and not on this thread
    jobs.pop()()
    st.tick()
    assert st.packet()["objects"]["session"]["fit"] == "free" and len(calls) == 1
    oc(st, "point_nudge", i=0, dx=0.4, dy=0.0)
    assert oc(st, "accept") is True
    assert len(calls) == 1 and st.objcal.session is not None and st.objcal.pose_for(BOX) is None
    assert st.packet()["objects"]["session"]["pending"] is True
    st.tick()
    assert len(calls) == 1 and len(jobs) == 1
    jobs.pop()()
    st.tick()                                                  # the answer arrives: accept finishes
    assert st.objcal.session is None and st.objcal.pose_for(BOX) is not None
    assert st.output().set.extra["objects"][BOX]["fit"] == "free"
    st.command({"cmd": "surf", "op": "undo"})
    assert st.objcal.pose_for(BOX) is None                     # still one undo step


def test_accept_with_a_fresh_fit_saves_at_once_without_solving_again(monkeypatch):
    st, c, jobs = _worker_session()
    jobs.pop()()
    st.tick()
    monkeypatch.setattr(J._pose, "solve", lambda *a, **k: 1 / 0)
    oc(st, "accept")
    assert st.objcal.session is None and st.objcal.pose_for(BOX) is not None and jobs == []


def test_a_deferred_accept_that_cannot_be_solved_keeps_the_session_and_says_why():
    st, c, jobs = _worker_session(pts=seen_corners()[:3])
    assert jobs == [] or jobs.pop()() is None
    st.tick()
    oc(st, "point_nudge", i=0, dx=0.4, dy=0.0)
    oc(st, "accept")
    st.tick()
    jobs.pop()()
    st.tick()
    s = st.packet()["objects"]["session"]
    assert s is not None and "more point" in s["note"] and s["pending"] is False
    assert st.objcal.pose_for(BOX) is None
    assert st.objcal.session.accepting is None                 # it is not accepted later by itself


def test_an_edit_takes_a_waiting_accept_back():
    st, c, jobs = _worker_session()
    jobs.pop()()
    st.tick()
    oc(st, "point_nudge", i=0, dx=0.4, dy=0.0)
    oc(st, "accept")
    st.tick()
    oc(st, "point_nudge", i=0, dx=0.4, dy=0.0)                 # the operator went on working
    jobs.pop()()
    st.tick()
    c[0] += 1.0
    st.tick()
    jobs.pop()()
    st.tick()
    assert st.objcal.session is not None and st.objcal.pose_for(BOX) is None
    assert st.packet()["objects"]["session"]["fit"] == "lens"


def test_a_lost_job_does_not_stop_the_next_session_from_solving():
    st, c, jobs = _worker_session()
    lost = jobs.pop()                                          # this one never comes back in time
    p, _, _ = projector()
    oc(st, "begin", model=BOX)
    place(st, c, seen_corners(), p)
    assert len(jobs) == 1
    lost()                                                     # the old answer, late: it is not this session's
    st.tick()
    assert st.packet()["objects"]["session"]["pending"] is True
    jobs.pop()()
    st.tick()
    assert st.packet()["objects"]["session"]["fit"] == "lens"


def test_answers_wait_in_a_queue_so_none_is_lost():
    import queue
    st, c, jobs = _worker_session()
    assert isinstance(st.objcal._done, queue.SimpleQueue)
    jobs.pop()()
    assert st.objcal._done.qsize() == 1
    st.tick()
    assert st.objcal._done.qsize() == 0 and st.objcal._running is None


def near_flat():
    face = [[sx, sy, 0.5] for sx in (-0.6, 0.0, 0.6) for sy in (-0.4, 0.4)]
    return np.array(face + [[0.0, 0.0, 0.4]])


def test_a_lens_from_nearly_flat_points_is_not_kept():
    st, c = store()
    p, _, _ = projector()
    oc(st, "begin", model=BOX)
    place(st, c, near_flat(), p, np.random.default_rng(3).normal(0, 0.5, (7, 2)))
    s = st.objcal.api_session()
    assert s["fit"] == "lens" and any("flat" in w for w in s["warnings"])
    oc(st, "accept")
    extra = st.output().set.extra
    assert extra["objects"][BOX]["fit"] == "lens" and extra["lens"] is None     # the pose is kept, the lens is not
    oc(st, "begin", model="model:other")
    place(st, c, seen_corners(), p)
    oc(st, "accept")
    assert st.output().set.extra["lens"] is not None            # a box gives a lens worth keeping


def test_a_saved_pose_remembers_the_model_it_was_made_for():
    st, c = store()
    p, _, _ = projector()
    src = dict(points=seen_corners().tolist(), landmarks=7, stamp=1234)
    st.objcal.points_of = lambda model: src
    oc(st, "begin", model=BOX)
    place(st, c, seen_corners(), p)
    oc(st, "accept")
    assert st.output().set.extra["objects"][BOX]["stamp"] == 1234
    pk = st.packet()["objects"]
    assert pk["poses"][0]["changed"] is False and "changed" not in pk.get("why", "")
    src["stamp"] = 99                                           # the file was replaced by another shape
    st._bump()
    pk = st.packet()["objects"]
    assert pk["poses"][0]["changed"] is True and "changed" in pk["why"]
    st.objcal.points_of = lambda model: None                    # not read yet: nothing is claimed
    st._bump()
    assert st.packet()["objects"]["poses"][0]["changed"] is False
    back = J.clean_object(json.loads(json.dumps(st.output().set.extra["objects"][BOX])))
    assert back["stamp"] == 1234
    assert J.clean_object(dict(back, stamp="x"))["stamp"] is None and "stamp" in J.clean_object({k: v for k, v in back.items() if k != "stamp"})


def test_the_panel_mock_knows_the_command():
    from stage.panel import dev_server
    assert "objcal" in dev_server.ENGINE_CMDS
