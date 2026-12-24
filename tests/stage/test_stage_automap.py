"""stage.mapping.automap: automatic mapping as the panel drives it, in a simulated room; what a surface remembers of a scan;
and that nothing of it is needed, loaded or started without being asked. No graphics card."""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.mapping import automap as A, measured as MS, outputs as O, surfaces as S, warp as W, wallscreen as WS  # noqa: E402
from stage.rig import sim  # noqa: E402
from stage.rig.room import Stop  # noqa: E402

SIZE = (640, 400)


class Rig:
    """A mapping store with automatic mapping over a simulated room; `next` is what the following job finds there."""

    def __init__(self, folder, scene="objects", busy="", **kw):
        self.store = O.MappingStore(None)
        self.store.attach_output(None, SIZE)
        self.kw, self.scene, self.opened, self.why = kw, scene, 0, busy
        self.auto = A.AutoMap(self.store, folder, devices=self.devices, names=lambda: ["Sim cam"], busy=lambda: self.why)

    def devices(self, wall, size, stopped, camera):
        self.opened += 1
        self.room = sim.Room(self.scene, projector=size, camera=(640, 360), **self.kw)
        return self.room.display, self.room.camera, self.room.clock

    def do(self, op, wait=True, **kw):
        self.auto.command(dict(kw, cmd="automap", op=op))
        if wait:
            self.wait()
        return self.got()

    def wait(self, seconds=150):
        end = time.time() + seconds
        while self.auto.running and time.time() < end:
            time.sleep(0.02)
        assert not self.auto.running, self.auto.words

    def got(self):
        return json.loads(self.auto.api()[1])

    @property
    def surfaces(self):
        return self.store.output().set.surfaces


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


@pytest.fixture(scope="module")
def reviewed(tmp_path_factory):
    """One scan, shared by the tests that only look."""
    r = Rig(tmp_path_factory.mktemp("scan"))
    r.first = r.do("scan", agree=True)
    return r


# ------------------------------------------------------------------ nothing without being asked

@pytest.mark.parametrize("op", ["scan", "check", "drift", "settle"])
def test_it_starts_only_with_a_persons_agreement(rig, op):
    for c in (dict(op=op), dict(op=op, agree="yes"), dict(op=op, agree=1)):
        with pytest.raises(ValueError, match="agree"):
            rig.auto.command(dict(c, cmd="automap"))
    assert rig.opened == 0 and rig.got()["phase"] == "idle"


def test_mapping_by_hand_loads_nothing_of_it():
    code = ("import sys\nfrom stage.mapping import outputs as O\ns = O.MappingStore(None)\n"
            "s.command(dict(cmd='surf', op='add'))\ns.command(dict(cmd='surf', op='warp_shape', id=1, shape='dome', amount=0.5))\n"
            "from stage.mapping.automap import AutoMap\nAutoMap(s, 'nowhere')\n"
            "print([m for m in sys.modules if m == 'cv2' or m.startswith('stage.rig')])")
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert p.stdout.strip() == "[]", p.stdout + p.stderr


def test_without_opencv_it_says_so_and_nothing_else_changes(rig, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    rig.auto.devices = lambda *a: __import__("cv2")
    d = rig.do("scan", agree=True)
    assert d["phase"] == "failed" and "opencv-python" in d["words"] and "by hand" in d["words"]


def test_a_show_that_is_performing_is_not_interrupted(tmp_path):
    r = Rig(tmp_path, busy="the timeline is playing")
    with pytest.raises(ValueError, match="timeline is playing"):
        r.do("scan", agree=True)
    r.why, r.store.dark = "", True
    with pytest.raises(ValueError, match="BLACKOUT"):
        r.do("scan", agree=True)
    assert r.opened == 0


def test_the_assistant_and_agents_may_not_start_it():
    from stage import assistant as sa
    from stage import mcp_server as M
    assert sa.COMMANDS["automap"]["allow"] is False and "automap" not in sa.allowed_commands()
    s = M.Stage("x", "http://127.0.0.1:1", "t", allow_live=True, allow_safety=True, allow_camera=True, allow_mapping=True)
    for op in ("scan", "apply", "put_back"):
        with pytest.raises(M.StageError, match="automap"):
            M.Hub([s])._prepare(s, dict(cmd="automap", op=op, agree=True), "live")      # not with every grant there is


def test_the_engine_carries_it_and_keeps_the_photos_out_of_a_repository(tmp_path):
    from stage import engine as E
    lib = tmp_path / "lib"
    (lib / "clips").mkdir(parents=True)
    eng = E.Engine(lib, tmp_path / "state")
    try:
        assert eng.live()["mapping"]["auto"]["phase"] == "idle" and json.loads(eng.automap_api()[1])["have_scan"] is False
        eng.submit(dict(cmd="automap", op="scan"))
        eng.frame(0.016)
        assert "agree" in eng.live()["errors"][-1]["error"]
        eng.player.playing = True
        assert "timeline" in eng._performing()
        eng.player.playing = False
        assert eng._performing() == ""
        eng.submit(dict(cmd="freeze", op="on"))
        eng.frame(0.016)
        assert "FREEZE" in eng._performing()
    finally:
        eng.close()
    assert eng.automap.folder == tmp_path / "state" / "wall_scan"
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    away = E._scan_home(tmp_path / "repo" / "stage_state")
    assert (tmp_path / "repo") not in away.parents and Path.home() in away.parents


# ------------------------------------------------------------------ scan, review, apply

def test_a_scan_ends_in_proposals_and_changes_nothing(reviewed):
    d = reviewed.first
    assert d["phase"] == "review" and [p["kind"] for p in d["proposals"]] == ["wall", "flat", "flat"], d["words"]
    assert reviewed.surfaces == [] and "until you say so" in d["words"] and d["photo"] == [640, 360] and "corrected" in d["lens"]
    assert reviewed.auto.photo()[:2] == b"\xff\xd8" and all("mask" not in p for p in d["proposals"])
    assert reviewed.room.display.closed


def test_accept_rename_reject_and_undo(tmp_path):
    r = Rig(tmp_path)
    r.store.command(dict(cmd="surf", op="add", name="Mine"))
    r.do("scan", agree=True)
    r.do("set", i=1, name="Speaker")
    r.do("set", i=2, use=False)
    d = r.do("apply")
    assert [s["name"] for s in r.surfaces] == ["Wall", "Mine", "Speaker"], "the wall lies under what was there"
    assert "auto" not in r.surfaces[1] and all(MS.edited(s) is False for s in (r.surfaces[0], r.surfaces[2])) and d["phase"] == "idle"
    r.store.command(dict(cmd="surf", op="warp", id=r.surfaces[2]["id"], mode="grid"))
    assert MS.edited(r.surfaces[2]), "an ordinary surface: it can be edited"
    r.store.command(dict(cmd="surf", op="undo"))
    r.store.command(dict(cmd="surf", op="undo"))
    assert [s["name"] for s in r.surfaces] == ["Mine"], "one undo step takes the whole result back"


def test_a_proposal_can_be_fitted_differently(reviewed):
    d = reviewed.do("set", i=1, fill="straight", cols=4, rows=3)
    p = d["proposals"][1]
    assert (p["fill"], p["cols"], p["rows"]) == ("straight", 4, 3) and p["surface"]["warp"]["cols"] == 4
    box = [[p["outline"][k][0], p["outline"][k][1]] for k in range(4)]
    d = reviewed.do("set", i=1, outline=box[:3] + [[box[3][0], box[3][1] - 10], [box[0][0], box[0][1] + 10]])
    assert len(d["proposals"][1]["outline"]) == 5
    before = d["proposals"][1]
    d = reviewed.do("set", i=1, outline=[[2, 2], [6, 2], [6, 6]])
    assert d["proposals"][1] == before and "did not work" in d["words"] and d["phase"] == "review"
    for bad in (dict(i=9, use=True), dict(i=1), dict(i=1, choice="keep"), dict(i=1, cols=3), dict(i=1, fill="face")):
        with pytest.raises(ValueError):
            reviewed.do("set", **bad)


def test_nothing_chosen_or_nothing_there_is_refused(rig):
    for op in ("apply", "put_back"):
        with pytest.raises(ValueError):
            rig.do(op)
    with pytest.raises(ValueError, match="no scan yet"):
        rig.do("drift", agree=True)


# ------------------------------------------------------------------ scanning again

def test_a_second_scan_keeps_hand_edits_and_offers_each_way(tmp_path):
    r = Rig(tmp_path)
    r.do("scan", agree=True)
    r.do("apply")
    box = next(s for s in r.surfaces if s["name"] == "Flat thing 1")
    r.store.command(dict(cmd="surf", op="rename", id=box["id"], name="Speaker"))
    r.store.command(dict(cmd="surf", op="set", id=box["id"], opacity=0.5))
    r.store.command(dict(cmd="surf", op="nudge", id=box["id"], i=0, dx=-6, dy=4))
    box = json.loads(json.dumps(r.store.output().set.get(box["id"])))
    d = r.do("scan", agree=True)
    by = {p["name"]: p for p in d["proposals"]}
    assert by["Speaker"]["match"] == box["id"] and by["Speaker"]["edited"] and by["Speaker"]["choice"] == "keep"
    assert by["Wall"]["choice"] == "new" and not by["Wall"]["edited"]
    n = len(r.surfaces)
    r.do("apply")
    now = r.store.output().set.get(box["id"])
    assert len(r.surfaces) == n and now["corners"] == box["corners"], "kept, not doubled"
    d = r.do("scan", agree=True)
    i = [p["name"] for p in d["proposals"]].index("Speaker")
    r.do("set", i=i, choice="both")
    r.do("apply")
    now, fresh = r.store.output().set.get(box["id"]), d["proposals"][i]["surface"]["corners"]
    assert np.abs(np.array(now["corners"][0]) - fresh[0] - (-6, 4)).max() < 0.3 and np.abs(np.array(now["corners"][2]) - fresh[2]).max() < 0.01
    assert now["name"] == "Speaker" and now["opacity"] == 0.5 and MS.edited(now)


def test_a_thing_that_is_gone_is_kept_and_named(tmp_path):
    r = Rig(tmp_path)
    r.do("scan", agree=True)
    r.do("apply")
    r.scene = "flat"
    d = r.do("scan", agree=True)
    assert len(d["proposals"]) == 1 and "Not found again" in d["words"] and "Flat thing 1" in d["words"]
    r.do("apply")
    assert len(r.surfaces) == 3


# ------------------------------------------------------------------ when it goes wrong

def test_cancel_and_blackout_stop_it_and_change_nothing(tmp_path):
    for how in ("cancel", "dark"):
        r = Rig(tmp_path / how)
        r.do("scan", wait=False, agree=True)
        time.sleep(0.3)
        with pytest.raises(ValueError, match="busy"):
            r.do("scan", agree=True)
        if how == "cancel":
            r.do("cancel", wait=False)
        else:
            r.store.dark = True
            r.auto.tick()
        r.wait()
        d = r.got()
        assert d["phase"] == "idle" and not r.surfaces and ("BLACKOUT" in d["words"] or "Stopped" in d["words"]) and not d["have_scan"]
        assert r.room.display.closed


@pytest.mark.parametrize("kw, words", [
    (dict(events=[{"kind": "camera_gone", "from": 12.0}]), "camera stopped"), (dict(look=(4.0, 0.0, 0.5)), "projector's picture"),
    (dict(events=[{"kind": "display_gone", "from": 12.0}]), "display is gone")])
def test_a_failed_scan_says_why_and_that_mapping_by_hand_goes_on(tmp_path, kw, words):
    r = Rig(tmp_path, **kw)
    r.store.command(dict(cmd="surf", op="add"))
    d = r.do("scan", agree=True)
    assert d["phase"] == "failed" and words in d["words"] and "by hand" in d["words"], d["words"]
    assert len(r.surfaces) == 1 and r.store.command(dict(cmd="surf", op="add"))


def test_a_poor_scan_says_so_and_keeps_what_it_found(tmp_path):
    r = Rig(tmp_path, ambient=0.5, light=0.25)
    d = r.do("scan", agree=True)
    assert (d["phase"] == "review" and "not a good one" in d["words"] and d["proposals"]) or (d["phase"] == "failed" and "by hand" in d["words"]), d["words"]


def test_a_driver_that_falls_over_does_not_take_stage_down(rig):
    def boom(*a):
        raise OSError("driver")
    rig.auto.devices = boom
    d = rig.do("scan", agree=True)
    assert d["phase"] == "failed" and "Something went wrong" in d["words"]


def test_the_room_check_reports_each_finding(rig):
    d = rig.do("check", agree=True)
    assert d["phase"] == "checked" and {f["name"] for f in d["findings"]} >= {"camera", "focus", "view", "darkness"} and "ready" in d["words"].lower()
    assert rig.do("cameras")["cameras"] == ["Sim cam"]


# ------------------------------------------------------------------ drift

def test_a_shoved_projector_is_put_back_for_measured_and_hand_made_surfaces_alike(tmp_path):
    r = Rig(tmp_path, texture=0.25, ambient=0.05)
    r.store.command(dict(cmd="surf", op="add", name="Mine"))
    r.store.command(dict(cmd="surf", op="warp_shape", id=1, shape="arch", amount=0.5))
    r.do("scan", agree=True)
    r.do("apply")
    before = {s["name"]: s for s in json.loads(json.dumps(r.surfaces))}
    r.kw["events"] = [{"kind": "shove", "from": 0.0}]
    d = r.do("drift", agree=True)
    assert d["phase"] == "drift" and d["drift"]["who"] == "projector", d["words"]
    r.do("put_back")
    for s in r.surfaces:
        want = r.room.proj_pixel(r.room.wall_at(np.array(before[s["name"]]["corners"])), True)
        assert np.abs(np.array(s["corners"]) - want).max() < 1.0, s["name"]
    d = r.do("drift", agree=True)
    assert d["drift"]["who"] == "nothing", "the scan went along: the same movement is not found, and corrected, twice"
    with pytest.raises(ValueError, match="no correction"):
        r.do("put_back")
    assert "auto" in r.surfaces[0] and not MS.edited(r.surfaces[0]) and "auto" not in next(s for s in r.surfaces if s["name"] == "Mine")
    r.store.command(dict(cmd="surf", op="undo"))
    assert json.loads(json.dumps(r.surfaces)) == list(before.values())


# ------------------------------------------------------------------ what a surface remembers

def surface(**kw):
    s = S.new_surface(1, SIZE, corners=[[100, 80], [540, 90], [530, 330], [110, 320]])
    st = S.SurfaceSet(SIZE, [s])
    if kw:
        st.apply(S.validate_cmd(dict(kw, cmd="surf", id=1)))
    return MS.mark(st.get(1), "scan-1"), st


def test_edits_are_noticed_and_survive_the_file_and_old_files_are_as_before(tmp_path):
    s, st = surface(op="warp_shape", shape="dome", amount=0.5)
    assert not MS.edited(s)
    back = S.clean_surface(json.loads(json.dumps(s)), SIZE, strict=True)
    assert back["auto"] == s["auto"] and not MS.edited(back)
    st.apply(S.validate_cmd(dict(cmd="surf", op="warp_nudge", id=1, sel=[[2, 2]], dx=3, dy=0)))
    assert MS.edited(st.get(1))
    assert "auto" not in S.clean_surface(dict(json.loads(json.dumps(s)), auto=dict(scan=3)), SIZE), "a broken memory: the surface stays"
    st.apply(S.validate_cmd(dict(cmd="surf", op="dup", id=1)))
    assert "auto" not in st.get(2) and "auto" in st.get(1)
    st.apply(S.validate_cmd(dict(cmd="surf", op="reset", id=1)))
    assert "auto" not in st.get(1) and "auto" not in S.new_surface(1)


def test_my_changes_are_put_on_top_of_a_new_measurement():
    s, st = surface(op="warp_shape", shape="dome", amount=0.5)
    st.apply(S.validate_cmd(dict(cmd="surf", op="warp", id=1, cols=8, rows=8)))
    st.apply(S.validate_cmd(dict(cmd="surf", op="warp_nudge", id=1, sel=[[4, 4]], dx=10, dy=0)))
    mine = st.get(1)
    new, _ = surface(op="warp_shape", shape="dome", amount=0.6)
    new = MS.shape_of(new)
    new["corners"] = [[x + 5, y - 3] for x, y in new["corners"]]
    got = MS.put(mine, MS.merged(mine, new, SIZE))
    assert (got["warp"]["cols"], got["warp"]["rows"]) == (8, 8)
    a, b = W.points_px(got), W.points_px(dict(got, warp=W.resample(new["warp"], 8, 8)))
    d = np.array(a) - np.array(b)
    k = 4 * 9 + 4
    assert abs(d[k][0] - 10) < 0.6 and abs(d[k][1]) < 0.6 and np.abs(np.delete(d, k, axis=0)).max() < 1.0


# ------------------------------------------------------------------ Stage's own window as the scan's display

def test_the_scans_pictures_wait_for_the_window_and_blackout_wins():
    wall = WS.WallScreen()
    assert wall.frame(0, SIZE) is None
    run = threading.Event()
    seen = []

    def window():
        while not run.is_set():
            fr = wall.frame(0, SIZE)
            if isinstance(fr, dict):
                seen.append((fr["seq"], fr["k"], fr["level"]))
            time.sleep(0.005)
    t = threading.Thread(target=window)
    t.start()
    try:
        d = WS.StageDisplay(wall, SIZE)
        a, b = d.fade(np.full((400, 640), 255, np.uint8), 0.4)
        assert 0.39 <= b - a < 1.0 and seen[-1][1] == 1.0 and wall.frame(1, SIZE) == "black" and d.alive()
        assert wall.frame(0, SIZE, dark=True)["dark"]
        assert d.measure(0.3)["fps"] > 20
        ks = [k for s, k, _ in seen if s == seen[-1][0]]
        assert len(ks) > 20 and max(np.diff(ks)) < 0.2, "a fade, not a jump"
        d.close()
        time.sleep(0.9)
        assert wall.frame(0, SIZE) is None and wall.frame(1, SIZE) is None
    finally:
        run.set()
        t.join()


def test_a_window_that_shows_nothing_is_noticed(monkeypatch):
    monkeypatch.setattr(WS, "GONE_S", 0.2)
    d = WS.StageDisplay(WS.WallScreen(), SIZE)
    with pytest.raises(Stop, match="output window"):
        d.fade(np.zeros((400, 640), np.uint8), 0.4)


def test_the_preview_draws_each_thing_where_its_surface_is(reviewed):
    img = A.picture(reviewed.first["proposals"], SIZE, SIZE)
    s = reviewed.first["proposals"][1]["surface"]
    x, y = np.mean(s["corners"], axis=0).astype(int)
    assert img.shape == (400, 640, 3) and img[y - 4:y + 4, x - 4:x + 4].max() > 60 and img[2, 2].max() == 0
