"""stage.picturecheck: the lights as the panel and the agents drive them, in a made-up room: who may switch the webcam on, what is kept, putting back, and the check at the start."""
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import picturecheck as PC  # noqa: E402
from stage.mapping import automap as A, outputs as O, surfaces as S  # noqa: E402
from stage.rig import capture, light as L, scan as SC, sim  # noqa: E402

SIZE = (960, 600)
SHOVE = (0.014, -0.009, 0.004)
RING = [[220.0, 160.0], [700.0, 150.0], [720.0, 460.0], [240.0, 470.0]]
SCANNED = {}


class Desk:
    """A store with one cut-out on it, the scan of a made-up room, and the check over both."""

    def __init__(self, folder, scan=True, **kept):
        self.kw, self.opened, self.closed, self.why, self.saved = {}, 0, 0, "", []
        self.store = O.MappingStore(None)
        self.store.attach_output(None, SIZE)
        self.store.command(dict(cmd="surf", op="replace", surfaces=[dict(S.new_surface(1, SIZE), cut=dict(rings=[RING]))]))
        if scan:
            if "s" not in SCANNED:
                r = sim.Room("uneven", projector=SIZE, camera=(960, 540), marks=0.6)
                cam = capture.Shooter(L.Light(r.display, r.clock), r.camera, r.clock)
                cam.measure_delay()
                SCANNED["s"] = SC.scan(cam)
            (folder / "auto" / "scan").mkdir(parents=True)
            SC.save(SCANNED["s"], folder / "auto" / "scan")
        self.am = A.AutoMap(self.store, folder / "auto", devices=self.devices, names=lambda: ["Sim cam"], busy=lambda: self.why)
        self.t = 0.0
        self.pc = PC.PictureCheck(self.am, folder, kept=kept, keep=self.saved.append, now=lambda: self.t)

    def devices(self, wall, size, stopped, camera):
        self.opened += 1
        self.room = r = sim.Room("uneven", projector=size, camera=(960, 540), marks=0.6, shove=SHOVE, **self.kw)
        was = r.camera.close
        r.camera.close = lambda: (was(), setattr(self, "closed", self.closed + 1))
        return r.display, r.camera, r.clock

    def do(self, do="run", who="panel", **kw):
        self.pc.command(dict(kw, cmd="check_picture", do=do), who)
        end = time.time() + 100
        while self.am.running and time.time() < end:
            time.sleep(0.01)
        assert not self.am.running
        return self.pc.packet()


@pytest.fixture
def desk(tmp_path):
    return Desk(tmp_path)


def states(p):
    return {x["name"]: x["state"] for x in p["lights"]}


# ------------------------------------------------------------------ the check, and putting back

def test_check_now_says_all_is_well_closes_the_webcam_and_saves_no_picture(desk, tmp_path):
    files = {p for p in tmp_path.rglob("*")}
    p = desk.do()
    assert set(states(p).values()) == {"good"} and p["state"] == "good" and p["words"] == "All is well." and p["ago"] == 0 and not p["camera_on"], p
    assert desk.opened == desk.closed == 1 and {q for q in tmp_path.rglob("*")} == files
    assert p["images"] == ["map"] and desk.pc.image("map")[:2] == b"\xff\xd8" and "image" not in json.dumps(p["lights"])
    assert max(h[3] for h in desk.room.display.history) <= 255 and min(b[0] - a[0] for a, b in zip(desk.room.display.history, desk.room.display.history[1:])) >= 0.549, "never quicker than the rule for flashing"


def test_a_bumped_projector_is_put_back_together_with_everything_and_undone_together(desk, tmp_path):
    desk.kw["events"] = [dict([("kind", "shove"), ("from", 0.0)])]
    p = desk.do()
    assert states(p)["fits"] == "stop" and p["can_fix"] and "Fix it" in p["words"] and "red" in p["holds"]
    before, scan = json.dumps(desk.store.output().set.surfaces), (tmp_path / "auto" / "scan" / "decode.npz").read_bytes()
    p = desk.do("fix")
    now = np.array(desk.store.output().set.surfaces[0]["cut"]["rings"][0])
    want = desk.room.proj_pixel(desk.room.wall_at(np.array(RING)), True)
    assert np.abs(now - want).max() < 1.5 and not p["can_fix"] and p["can_undo"] and states(p)["fits"] == "none" and p["holds"] == ""
    p = desk.do()
    assert states(p)["fits"] == "good", "checked again it fits: the scan went along"
    assert (tmp_path / "auto" / "scan" / "decode.npz").read_bytes() != scan and json.dumps(desk.store.output().set.surfaces) != before


def test_scan_and_put_back_when_three_stills_are_not_enough(desk, tmp_path, monkeypatch):
    from stage.rig import picture as P
    monkeypatch.setattr(P, "EXACT", -1.0)                             # as if the stills were never sure
    desk.kw["events"] = [dict([("kind", "shove"), ("from", 0.0)])]
    p = desk.do()
    assert states(p)["fits"] == "stop" and not p["can_fix"] and p["can_rescan"] and "Scan and put back" in p["words"]
    with pytest.raises(ValueError, match="agree"):
        desk.do("rescan")
    monkeypatch.undo()
    before = json.loads(json.dumps(desk.store.output().set.surfaces))
    was = (tmp_path / "auto" / "scan" / "decode.npz").read_bytes()
    desk.do("rescan", agree=True)
    desk.pc.tick()
    now = np.array(desk.store.output().set.surfaces[0]["cut"]["rings"][0])
    want = desk.room.proj_pixel(desk.room.wall_at(np.array(RING)), True)
    p = desk.pc.packet()
    assert np.abs(now - want).max() < 1.5 and p["can_undo"] and "was put back" in p["words"]
    assert states(desk.do())["fits"] == "good"
    desk.pc._fixed = desk.pc._fixed or None
    assert (tmp_path / "auto" / "scan" / "decode.npz").read_bytes() != was and before != desk.store.output().set.surfaces


def test_a_guess_is_not_made_by_itself(desk):
    turn = [[1, 0, 4.0], [0, 1, 0], [0, 0, 1]]
    doubt = np.full((4, 6), 1.0)
    fit = dict(turn=turn, doubt=doubt.tolist())
    assert desk.pc._unsure(fit, SIZE) == []
    doubt[1, 1] = 30.0                                                # just where the cut-out lies
    names = desk.pc._unsure(dict(fit, doubt=doubt.tolist()), SIZE)
    assert len(names) == 1
    desk.pc._turn, desk.pc._vague = turn, names
    before = json.loads(json.dumps(desk.store.output().set.surfaces))
    desk.pc.tick()
    assert desk.store.output().set.surfaces == before and desk.pc.packet()["vague"] == names
    desk.do("fix")
    p = desk.pc.packet()
    assert p["can_undo"] and p["vague"] == [] and names[0] in p["words"] and desk.store.output().set.surfaces != before


@pytest.mark.parametrize("way", ["undo", "mapping"])
def test_undo_takes_the_files_back_too_also_the_mappings_own_undo(desk, tmp_path, way):
    desk.kw["events"] = [dict([("kind", "shove"), ("from", 0.0)])]
    desk.do()
    f = tmp_path / "auto" / "scan" / "decode.npz"
    before, scan = json.loads(json.dumps(desk.store.output().set.surfaces)), f.read_bytes()
    desk.do("fix")
    assert f.read_bytes() != scan
    desk.pc.tick()
    if way == "undo":
        desk.do("undo")
    else:
        desk.store.command(dict(cmd="surf", op="undo"))
        desk.pc.tick()
    assert json.loads(json.dumps(desk.store.output().set.surfaces)) == before and f.read_bytes() == scan and not desk.pc.packet()["can_undo"]


def test_without_a_scan_and_without_light(tmp_path):
    d = Desk(tmp_path, scan=False)
    p = d.do()
    assert states(p)["fits"] == "none" and p["state"] == "none" and "not whether the map fits" in p["words"] and not p["can_fix"]            # what was not compared is not called good
    with pytest.raises(ValueError, match="nothing to put back"):
        d.do("fix")
    d.kw["light"] = 0.0002
    p = d.do()
    assert states(p)["light"] == "stop" and "is the projector on" in p["words"].lower() and p["holds"] and d.opened == d.closed == 2
    d.do("anyway", on=True)
    assert d.pc.packet()["holds"] == "", "a person decides"


def test_help_me_aim_shows_arrows_and_leaves_no_picture_behind(desk):
    seen = []
    desk.kw["look"] = (0.0, -0.20, 2.0)
    change = desk.am._changed
    desk.am._changed = lambda: (change(), seen.append((list(desk.pc.arrows), desk.pc.words, desk.pc.image("webcam"))))

    def devices(*a):
        out = Desk.devices(desk, *a)
        r, hold = desk.room, desk.room.display.hold

        def held(s):
            hold(s)
            if r.clock.now() > 9 and r._maps:                         # the person tilts the screen back
                d = np.array((0.0, -0.68, 2.0)) - r.cam_at
                r.cam_R, r._maps = sim.rot(np.arctan2(d[0], d[2]), -np.arctan2(d[1], np.hypot(d[0], d[2]))), {}
                r._still = (None, None)
                r.clock.t += 0.5
        r.display.hold = held
        return out
    desk.am.devices = devices
    p = desk.do("aim")
    up = [x for x in seen if "up" in x[0]]
    assert up and "back" in up[0][1] and up[0][2][:2] == b"\xff\xd8" and "Press Check now" in p["words"] and p["images"] == [] and p["arrows"] == [] and desk.opened == desk.closed == 1


# ------------------------------------------------------------------ who may do what

@pytest.mark.parametrize("who", ["agent", "assistant", "mcp", None])
def test_an_ai_only_asks_until_a_person_allows_it(desk, who):
    with pytest.raises(ValueError, match="switched on by a person"):
        desk.do(who=who)
    for do in ("fix", "rescan", "aim", "undo", "allow", "auto", "anyway", "later"):
        with pytest.raises(ValueError, match="for a person"):
            desk.do(do, who=who, on=True, agree=True)
    assert desk.opened == 0
    assert desk.do("ask", who=who)["asked"]
    desk.do("allow", on=False)
    with pytest.raises(ValueError, match="said no"):
        desk.do("ask", who=who)
    desk.do("allow", on=True)
    assert desk.do(who=who)["state"] == "good" and desk.opened == 1


def test_not_over_a_blackout_nor_a_show_nor_while_the_hands_have_the_camera(desk):
    desk.store.dark = True
    with pytest.raises(ValueError, match="BLACKOUT"):
        desk.do()
    desk.store.dark = False
    desk.why = "the Full show is running"
    with pytest.raises(ValueError, match="off the wall for about 15 seconds"):
        desk.do()
    desk.do("allow", on=True)
    with pytest.raises(ValueError, match="not now"):
        desk.do(who="agent", during_show=True)
    assert desk.do(during_show=True)["state"] == "good", "a person may, when they say so"
    desk.why = "Live hands uses a camera"
    with pytest.raises(ValueError, match="switch it off there"):
        desk.do(during_show=True)


def test_blackout_ends_it_at_once(desk):
    desk.pc.command(dict(do="run"), "panel")
    desk.store.dark = True
    desk.am.tick()
    end = time.time() + 20
    while desk.am.running and time.time() < end:
        time.sleep(0.01)
    assert not desk.am.running and desk.opened == desk.closed and desk.pc.packet()["lights"] == []


# ------------------------------------------------------------------ at the start

def wait(d):
    end = time.time() + 60
    while d.am.running and time.time() < end:
        time.sleep(0.01)


def test_at_the_start_it_is_offered_and_runs_by_itself_only_once_that_was_chosen(tmp_path):
    d = Desk(tmp_path / "a")
    d.pc.tick(None)
    d.pc.tick("projector")
    d.t = 4
    d.pc.tick("projector")
    assert d.pc.packet()["offer"] and d.opened == 0
    d.do("later")
    assert not d.pc.packet()["offer"]
    d.do("auto", on=True)
    assert d.saved[-1]["auto"] is True
    d.pc.tick("another projector")
    d.t = 8
    d.pc.tick("another projector")
    wait(d)
    assert d.opened == 1 and d.pc.packet()["state"] == "good", "after a change of display too"
    d.pc.tick("another projector")
    assert not d.am.running


def test_by_itself_never_into_a_show(tmp_path):
    d = Desk(tmp_path, auto=True)
    d.pc.tick("projector", performing="the Full show is running")
    d.t = 4
    d.pc.tick("projector", performing="the Full show is running")
    assert d.opened == 0 and d.pc.packet()["offer"]
    e = Desk(tmp_path / "b", scan=False, auto=True)
    e.pc.tick("projector")
    e.t = 4
    e.pc.tick("projector")
    assert e.opened == 0 and not e.pc.packet()["offer"], "without a scan there is nothing to compare"


# ------------------------------------------------------------------ no Claude, no network, no model

def test_it_needs_no_network_no_ai_no_key_and_no_other_program(desk, monkeypatch):
    import os

    def no(*a, **k):
        raise AssertionError("the check must not do this")
    for k in list(os.environ):
        if any(w in k.upper() for w in ("KEY", "TOKEN", "CLAUDE", "ANTHROPIC", "OPENAI", "GEMINI", "GOOGLE")):
            monkeypatch.delenv(k)
    monkeypatch.setattr(socket, "socket", no)
    monkeypatch.setattr(socket, "create_connection", no)
    monkeypatch.setattr(subprocess, "Popen", no)
    monkeypatch.setattr(os, "system", no)
    before = set(sys.modules)
    assert desk.do()["state"] == "good"
    new = {m.split(".")[0] for m in set(sys.modules) - before}
    assert not new & {"torch", "onnxruntime", "transformers", "anthropic", "openai", "requests", "httpx", "urllib3"}


def test_the_command_is_checked_and_the_settings_are_cleaned():
    for bad in (dict(do="dance"), dict(do="auto"), dict(do="run", on="yes"), dict(do="run", camera=True), dict(do="run", x=1)):
        with pytest.raises(ValueError):
            PC.clean(bad)
    assert PC.clean({}) == dict(do="run") and PC.clean_kept(dict(auto=1, camera=[2])) == dict(auto=False, camera=None) and PC.clean_kept(None) == PC.DEFAULTS


def _pushed(desk, dx):
    desk.pc._turn, desk.pc._vague = [[1, 0, dx], [0, 1, 0], [0, 0, 1]], []


def test_one_thing_that_leaves_the_picture_does_not_stop_the_rest(desk):
    from stage.mapping import surfaces as S
    a, b = dict(S.new_surface(1, SIZE, "Cloth"), cut=dict(rings=[RING])), dict(S.new_surface(2, SIZE, "Lamp"), cut=dict(rings=[[[880, 100], [950, 100], [950, 200], [880, 200]]]))
    desk.store.command(dict(cmd="surf", op="replace", surfaces=[a, b]))
    before = json.loads(json.dumps(desk.store.output().set.surfaces))
    _pushed(desk, 200.0)
    desk.do("fix")
    now = {s["name"]: s for s in desk.store.output().set.surfaces}
    assert now["Cloth"]["cut"]["rings"][0][0][0] == pytest.approx(RING[0][0] + 200, abs=0.01) and now["Cloth"]["enabled"]
    assert not now["Lamp"]["enabled"] and "Lamp" in desk.pc.words and "outside the picture" in desk.pc.words
    desk.do("undo")
    assert desk.store.output().set.surfaces == before


def test_when_a_file_cannot_be_written_nothing_has_moved(desk, monkeypatch):
    from stage.mapping import putback as PB
    before = json.loads(json.dumps(desk.store.output().set.surfaces))
    _pushed(desk, 12.0)
    monkeypatch.setattr(PB, "files", lambda *a: (_ for _ in ()).throw(OSError("the disk is full")))
    with pytest.raises(ValueError, match="nothing was changed"):
        desk.pc.command(dict(cmd="check_picture", do="fix"), "panel")
    p = desk.pc.packet()
    assert desk.store.output().set.surfaces == before and not p["can_undo"] and p["can_fix"], "it can be tried again"


def test_a_map_that_was_not_compared_is_not_called_well():
    from stage.picturecheck import summary
    from stage.rig import indicators as I
    x = [I.light(n, "none" if n in ("fits", "webcam", "way") else "good", "Not checked: there is no scan of this room yet." if n == "fits" else "ok") for n in I.NAMES]
    assert I.worst(x) == "none" and "All is well" not in summary(x) and "no scan" in summary(x)
    y = [dict(q, state="good") if q["name"] == "fits" else q for q in x]
    assert I.worst(y) == "good" and summary(y) == "All is well."
