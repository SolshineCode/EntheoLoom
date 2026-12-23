"""stage.lean.cammap: in Lean Mode the camera stays shut unless a person allows it for mapping, and what the small scan measures.
Everything happens in the rig's simulated room: no camera, no projector, no graphics card."""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.lean import cammap as M  # noqa: E402
from stage.mapping import outputs as O  # noqa: E402
from stage.rig import light as L, sim  # noqa: E402
from stage.rig.capture import Shooter  # noqa: E402
from stage.rig.room import Stop  # noqa: E402

SIZE = (640, 400)


class Rig:
    def __init__(self, folder, scene="objects", names=("Sim front", "Sim rear"), **kw):
        self.store = O.MappingStore(None)
        self.store.attach_output(None, SIZE)
        self.t, self.opened, self.kw, self.scene, self.folder = 0.0, 0, kw, scene, folder
        self.auto = M.LeanAutoMap(self.store, folder, devices=self.devices, names=lambda: list(names), permit=M.Permit(now=lambda: self.t))

    def devices(self, wall, size, stopped, camera):
        self.opened += 1
        self.room = sim.Room(self.scene, projector=size, camera=(640, 360), **self.kw)
        return self.room.display, self.room.camera, self.room.clock

    def do(self, op, **kw):
        self.auto.command(dict(kw, cmd="automap", op=op))
        self.wait()

    def wait(self):
        end = time.time() + 150
        while self.auto.running and time.time() < end:
            time.sleep(0.02)
        assert not self.auto.running, self.auto.words


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


# ------------------------------------------------------------------ the switch

def test_nothing_opens_the_camera_without_the_persons_yes(rig):
    for op in ("scan", "check", "drift"):
        with pytest.raises(ValueError, match="unless you allow it for mapping"):
            rig.auto.command(dict(cmd="automap", op=op, agree=True))
    with pytest.raises(ValueError, match="unless you allow it"):
        rig.auto.command(dict(cmd="automap", op="cameras"))
    with pytest.raises(ValueError, match="agree"):
        rig.auto.command(dict(cmd="automap", op="allow", on=True))
    assert rig.opened == 0 and rig.auto.packet()["permit"] == dict(on=False, left_s=0)


def test_it_goes_off_by_itself(rig):
    rig.do("allow", on=True, agree=True)
    assert rig.auto.packet()["permit"] == dict(on=True, left_s=600) and rig.auto.cameras == ["Sim front", "Sim rear"] and rig.opened == 0
    rig.t = 599
    rig.auto.tick()
    assert rig.auto.permit.on
    rig.t = 601
    rig.auto.tick()
    assert not rig.auto.permit.on
    rig.do("allow", on=True, agree=True)
    rig.do("scan", agree=True)
    assert rig.auto.phase == "review" and rig.opened == 1 and not rig.auto.permit.on, "a finished scan locks the camera"
    with pytest.raises(ValueError):
        rig.do("scan", agree=True)


def test_locking_it_stops_a_running_scan(rig):
    rig.do("allow", on=True, agree=True)
    rig.auto.command(dict(cmd="automap", op="scan", agree=True))
    assert rig.auto.working()
    rig.do("allow", on=False)
    assert not rig.auto.working() and rig.auto.phase != "review" and not rig.auto.permit.on and not rig.auto.proposals


def test_a_permission_is_never_remembered(tmp_path):
    rig = Rig(tmp_path)
    rig.do("allow", on=True, agree=True)
    assert not Rig(tmp_path).auto.permit.on
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_outside_lean_mode_there_is_no_such_switch(tmp_path):
    from stage.mapping.automap import AutoMap
    a = AutoMap(O.MappingStore(None), tmp_path)
    with pytest.raises(ValueError, match="only needed in Lean"):
        a.command(dict(cmd="automap", op="allow", on=True, agree=True))
    assert "permit" not in a.packet()


def test_without_a_camera_it_says_where_to_look(tmp_path):
    rig = Rig(tmp_path, names=())
    rig.do("allow", on=True, agree=True)
    assert "Mapping by hand works without one" in rig.auto.words and "chipset driver" in rig.auto.words and "USB webcam" in rig.auto.words


def test_lean_mode_puts_the_switch_in_and_loads_no_camera_code(tmp_path):
    code = ("import sys; from pathlib import Path; sys.path.insert(0, r'%s')\n"
            "from stage.engine import Engine; from stage.lean.profile import select_profile\n"
            "from stage.lean.gate import CapabilityGate\n"
            "import stage.lean.cammap as M; from stage.mapping.automap import AutoMap\n"
            "assert issubclass(M.LeanAutoMap, AutoMap) and 'cv2' not in sys.modules and 'stage.rig' not in sys.modules\n" % ROOT)
    p = subprocess.run([sys.executable, "-c", code.replace("from stage.lean.profile import select_profile\n", "\n")], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


# ------------------------------------------------------------------ the small scan

def shooter(room, **kw):
    cam = Shooter(L.Light(room.display, room.clock), room.camera, room.clock, average=2, **kw)
    cam.measure_delay()
    cam.expose()
    return cam


@pytest.mark.parametrize("size,most", [((1280, 720), 35), ((1920, 1080), 37)])
def test_few_patterns_and_still_within_two_projector_pixels(size, most):
    room = sim.Room("objects", projector=size, camera=(640, 360))
    cam = shooter(room)
    n = cam.light.changes
    r = M.scan(cam)
    assert cam.light.changes - n <= most and r["trusted"] > 0.85 and r["size"] == size
    from stage.rig import scan as SC
    full = SC.scan(shooter(sim.Room("objects", projector=size, camera=(640, 360))))
    both = r["ok"] & full["ok"]
    e = np.hypot(r["px"] - full["px"], r["py"] - full["py"])[both]
    assert np.median(e) < 1.0 and np.percentile(e, 95) < 2.0


def test_a_light_that_drifts_does_not_spoil_it():
    room = sim.Room("objects", projector=SIZE, camera=(640, 360))
    cam = shooter(room)
    read, t0 = room.camera.read, room.clock.now()

    def drifting():
        f = read()
        k = 1.0 - 0.12 * min((room.clock.now() - t0) / 40.0, 1.0)          # an exposure that cannot be held: 12 % darker at the end
        return f._replace(img=np.clip(f.img * k, 0, 255).astype(np.uint8))
    room.camera.read = drifting
    r = M.scan(cam, tries=1)
    assert r["trusted"] > 0.8


def test_an_interrupted_scan_goes_on_where_it_stopped():
    room = sim.Room("objects", projector=SIZE, camera=(640, 360))
    stop_at = [18]
    cam = shooter(room)
    n0 = cam.light.changes

    def guard():
        if cam.light.changes - n0 >= stop_at[0]:
            raise Stop("asked", "stopped")
    cam.guard = guard
    half = {}
    with pytest.raises(Stop):
        M.scan(cam, half)
    kept = len(half["done"])
    assert kept >= 6
    stop_at[0] = 10 ** 6
    n = cam.light.changes
    r = M.scan(cam, half)
    assert r["trusted"] > 0.85 and half == {} and cam.light.changes - n < 34 - 2 * kept + 3


def test_half_a_scan_from_another_place_is_not_used():
    room = sim.Room("objects", projector=SIZE, camera=(640, 360))
    said = []
    cam = shooter(room, log=said.append)
    white, black = np.full((360, 640), 200, np.float32), np.zeros((360, 640), np.float32)
    white[:, 300:] = 60
    half = dict(start=(white, black, np.ones((360, 640), bool)), size=SIZE, done={("x", 0): white}, at=0.0)
    r = M.scan(cam, half)
    assert r["trusted"] > 0.85 and any("has moved since" in s for s in said)


def test_the_memory_it_takes_is_modest():
    code = ("import sys; sys.path.insert(0, r'%s')\n"
            "from stage.rig import sim, light as L, find, lens; from stage.rig.capture import Shooter\n"
            "from stage.lean import cammap as M, machine\n"
            "room = sim.Room('objects', projector=(1920, 1080), camera=(640, 360))\n"
            "cam = Shooter(L.Light(room.display, room.clock), room.camera, room.clock, average=2)\n"
            "r = M.scan(cam); find.propose(r, lens.estimate(r)['lens']); print(machine.peak_mb())\n" % ROOT)
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert p.returncode == 0 and float(p.stdout.split()[-1]) < 500, p.stdout + p.stderr


def test_throwing_the_result_away_deletes_the_photo(rig):
    rig.do("allow", on=True, agree=True)
    rig.do("scan", agree=True)
    assert (rig.folder / "scan" / "photo.jpg").is_file()
    rig.do("discard")
    assert not (rig.folder / "scan").exists() and not rig.auto.have_scan


def test_what_it_finds_becomes_surfaces_only_when_accepted(rig):
    rig.do("allow", on=True, agree=True)
    rig.do("scan", agree=True)
    assert rig.store.output().set.surfaces == [] and any(p["kind"] == "wall" for p in rig.auto.proposals)
    rig.do("apply")
    assert len(rig.store.output().set.surfaces) >= 2


# ------------------------------------------------------------------ the show stops meanwhile

def test_the_show_and_its_clips_make_room_for_the_scan():
    from stage.lean.mapping_out import LeanMapping
    freed, busy = [], [False]
    m = LeanMapping(scanning=lambda: busy[0], free=lambda: freed.append(1))
    plan = dict(master=1.0, layers=[dict(draws=[dict(clip_id="a")])], preview=[1], comp_fx=[2])
    assert m.stopped(plan) is None and not freed
    busy[0] = True
    assert m.stopped(plan) == dict(master=1.0, layers=[], preview=[], comp_fx=[]) and m.stopped(plan) and freed == [1]
    busy[0] = False
    assert m.stopped(plan) is None and plan["layers"]


def test_a_scan_that_finds_nothing_locks_the_camera_too(rig, monkeypatch):
    from stage.rig import find
    monkeypatch.setattr(find, "propose", lambda r, lens: [])
    rig.do("allow", on=True, agree=True)
    rig.do("scan", agree=True)
    assert rig.auto.phase == "failed" and not rig.auto.permit.on and rig.auto.have_scan
    rig.do("discard")
    assert not (rig.folder / "scan").exists()
