"""stage.rig against a simulated room: light, scan, fit, metrics, the check, the night. No graphics card, no devices."""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.mapping import objscan, outputs as O  # noqa: E402
from stage.rig import capture, check as C, devices as D, fit, light as L, metrics as M, night as N, scan as SC, session as SE, sim  # noqa: E402
from stage.rig.room import Stop  # noqa: E402

SMALL = dict(projector=(640, 400), camera=(640, 360))


def rig(scene="uneven", **kw):
    r = sim.Room(scene, **{**SMALL, **kw})
    return r, capture.Shooter(L.Light(r.display, r.clock), r.camera, r.clock)


def error(r, s, knocked=False):
    px, py, lit = r.truth(knocked)
    return np.hypot(s["px"] - px, s["py"] - py)[s["ok"]], float((s["ok"] & lit).sum() / lit.sum()), int((s["ok"] & ~lit).sum())


@pytest.fixture(scope="module")
def scanned():
    r, cam = rig()
    cam.measure_delay()
    return r, cam, SC.scan(cam)


# ------------------------------------------------------------------ light

def test_large_areas_never_change_more_than_twice_a_second_and_always_fade():
    r, cam = rig()
    for k in range(12):
        cam.light.show(L.flat(r.psize, 255 * (k % 2)), fade=0.0)       # as fast as it can be asked
    starts = np.array([h[0] for h in r.display.history])
    assert np.diff(starts).min() >= 0.5 and min(h[1] for h in r.display.history) >= 0.4


def test_a_whole_scan_keeps_to_that_rule(scanned):
    h = scanned[0].display.history
    assert np.diff([x[0] for x in h]).min() >= 0.5 and min(x[1] for x in h) >= 0.4


def test_every_pattern_has_its_inverse():
    for axis, b, img, inv in L.gray_code((640, 400)):
        assert (img + inv == 255).all()
    w = {(a, k): p.astype(int) for a, k, p in L.waves((640, 400))}
    for a in "xy":
        for k in (0, 1):
            assert np.abs(w[(a, k)] + w[(a, k + 2)] - 255).max() <= 1


# ------------------------------------------------------------------ the scan

def test_the_delay_is_measured(scanned):
    assert 0.0 <= scanned[1].delay - (0.09 - 1 / 30) < 0.08


def test_the_scan_finds_the_true_projector_pixel(scanned, capsys):
    r, _, s = scanned
    e, cover, wrong = error(r, s)
    with capsys.disabled():
        print(f"\n  scan: median {np.median(e):.3f} px, 95 % {np.percentile(e, 95):.3f}, 99 % {np.percentile(e, 99):.3f}; {cover:.1%} of the lit pixels, "
              f"{wrong} wrong; its own estimate {np.median(s['sigma'][s['ok']]):.3f}; {s['seconds']:.0f} s")
    assert np.median(e) < 0.12 and np.percentile(e, 95) < 0.3 and cover > 0.97 and wrong < 30 and s["why"] == []


def test_its_own_estimate_of_the_error_is_honest(scanned):
    r, _, s = scanned
    e, _, _ = error(r, s)
    assert 0.4 < np.median(s["sigma"][s["ok"]]) / np.median(e) < 2.5


@pytest.mark.parametrize("bad", [dict(noise=6.0), dict(ambient=0.12), dict(blur=1.5), dict(camera_gamma=1.4), dict(k1=-0.15), dict(wheel=0.08)])
def test_noise_room_light_blur_and_other_curves(bad):
    r, cam = rig(**bad)
    cam.measure_delay()
    e, cover, wrong = error(r, SC.scan(cam))
    assert np.median(e) < 0.45 and cover > 0.9 and wrong < 60, (np.median(e), cover, wrong)


def test_a_person_walking_through_costs_time_not_accuracy():
    r, cam = rig(events=[{"kind": "person", "from": 12.0, "to": 21.0}])
    cam.measure_delay()
    s = SC.scan(cam)
    e, cover, _ = error(r, s)
    assert s["discarded"] >= 1 and cam.waited > 5 and np.median(e) < 0.12 and np.percentile(e, 99) < 1.5 and cover > 0.97


def test_a_lamp_switched_on_for_good_starts_the_scan_again_in_the_new_light():
    r, cam = rig(events=[{"kind": "lamp", "from": 15.0}])
    said = []
    cam.log = said.append
    cam.measure_delay()
    e, cover, _ = error(r, SC.scan(cam))
    assert any("scanning again" in w for w in said) and np.median(e) < 0.2 and cover > 0.9


def test_a_knocked_camera_is_noticed_and_the_scan_repeated():
    r, cam = rig(events=[{"kind": "knock", "from": 15.0}])
    cam.measure_delay()
    e, _, _ = error(r, SC.scan(cam), knocked=True)
    assert np.median(e) < 0.12


def test_a_scan_that_sees_nothing_says_so():
    r, cam = rig(look=(4.0, 0.0, 0.5))
    with pytest.raises(Stop) as ex:
        SC.scan(cam)
    assert ex.value.kind == "unusable" and "pointing" in str(ex.value)


def test_the_saved_scan_is_what_stage_already_reads(scanned, tmp_path):
    r, _, s = scanned
    SC.save(s, tmp_path)
    px, py, _ = r.truth()
    got = objscan.lookup(objscan.load(tmp_path), 320, 180)
    assert abs(got["x"] - px[180, 320]) < 0.5 and abs(got["y"] - py[180, 320]) < 0.5
    back = SC.load(tmp_path)
    assert np.array_equal(back["ok"], s["ok"]) and (tmp_path / "confidence.png").is_file()


# ------------------------------------------------------------------ from a scan to a warp, measured in a photo

def test_the_fitted_warp_makes_the_picture_straight_for_the_camera(scanned, capsys):
    r, cam, s = scanned
    rect = fit.rectangle(s["ok"])
    pic, at = L.dots((1280, 720), 15, 9)
    got = {}
    for n in (1, 8):
        surf, rep = fit.grid(s, rect, n, n)
        got[n], _ = M.dots(cam.photo(sim.draw_flat_card(fit.store_of(surf, r.psize), pic, r.psize)), s["black"], at, 15, 9, rect)
        assert rep["folded"] == 0 and got[n]["found"] == 135
    # and the truth: where the camera really sees the places of the picture
    st = np.random.default_rng(2).random((400, 2))
    q = fit.places(surf, st)
    px, py, lit = r.truth()
    want = np.array(rect[:2]) + st * (rect[2] - rect[0], rect[3] - rect[1])
    i = want.astype(int)
    off = np.hypot(px[i[:, 1], i[:, 0]] - q[:, 0], py[i[:, 1], i[:, 0]] - q[:, 1])
    with capsys.disabled():
        print(f"\n  picture on the wall, camera px: corners only {got[1]['placed']}, 8 x 8 grid {got[8]['placed']}; against the truth {np.median(off):.2f} projector px")
    assert got[8]["placed"] < 0.35 and got[8]["straight"] < 0.2 and got[1]["placed"] > 5 * got[8]["placed"] and np.median(off) < 1.0


def test_the_result_is_an_ordinary_surface_a_person_can_edit(scanned):
    surf, _ = fit.grid(scanned[2], fit.rectangle(scanned[2]["ok"]), 6, 4)
    st = O.MappingStore(None)
    st.attach_output(None, scanned[0].psize)
    st.command(dict(cmd="surf", op="replace", surfaces=[json.loads(json.dumps(surf))]))
    assert st.command(dict(cmd="surf", op="warp_nudge", id=1, sel=[[2, 2]], dx=3, dy=0))
    assert st.command(dict(cmd="surf", op="undo"))


def test_dots_are_measured_to_a_twentieth_of_a_pixel():
    at = L.dots((1280, 720), 15, 9)[1]
    rect = (50.0, 40.0, 590.0, 340.0)
    p = np.zeros((380, 640), np.float32)
    yy, xx = np.mgrid[0:380, 0:640] + 0.5
    for u, v in at:
        x, y = 50 + u * 540 + 0.7, 40 + v * 300 - 0.4
        p += 200 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 18)
    m, _ = M.dots(p, np.zeros_like(p), at, 15, 9, rect)
    assert abs(m["placed"] - np.hypot(0.7, 0.4)) < 0.05 and m["straight"] < 0.05 and m["even"] < 0.05


def test_spill_and_edges_are_seen():
    white, dark = np.full((360, 640), 200, np.float32), np.zeros((360, 640), np.float32)
    p = np.zeros((360, 640), np.float32)
    p[80:280, 100:500] = 200
    good = M.lit_area(p, dark, white, (100, 80, 500, 280))
    p[80:280, 500:540] = 200
    bad = M.lit_area(p, dark, white, (100, 80, 500, 280))
    assert good["edge"] < 0.6 and good["spill"] == 0 and bad["spill"] > 0.03 and bad["edge"] > 4 and good["evenness"] == 1.0


# ------------------------------------------------------------------ rig check

@pytest.mark.parametrize("name, state, kw", [
    (None, "ok", {}),
    ("smoothness", "warn", dict(window_fps=15.0)),
    ("projector", "warn", dict(native=(1280, 800))),
    ("focus", "fail", dict(blur=4.0)),
    ("darkness", ("warn", "fail"), dict(ambient=0.35)),
    ("angle", "warn", dict(camera_at=(0.08, -0.05, 0.0))),
    ("view", ("warn", "fail"), dict(look=(1.0, -0.68, 2.0))),
    ("bands", "warn", dict(wheel=0.12)),
    ("stillness", "fail", dict(events=[{"kind": "person", "from": 3.0, "to": 9.0}])),
    ("steadiness", "fail", dict(events=[{"kind": "knock", "from": 20.0}])),
    ("camera", "fail", dict(events=[{"kind": "camera_gone", "from": 12.0}])),
    ("display", "fail", dict(events=[{"kind": "display_gone", "from": 12.0}])),
])
def test_the_check_names_each_fault_and_how_to_fix_it(tmp_path, name, state, kw):
    r, cam = rig(**kw)
    rep = C.check(cam, tmp_path, "test", say=lambda w: None)
    states = {i["name"]: i["state"] for i in rep.items}
    assert (tmp_path / "check.jpg").stat().st_size > 2000 and json.loads((tmp_path / "check.json").read_text())["result"] == rep.worst()
    if name is None:
        assert rep.worst() == "ok" and r.clock.now() < 60, states
        return
    hit = [i for i in rep.items if i["name"] == name and i["state"] != "ok"]
    assert hit and hit[-1]["state"] in state and len(hit[-1]["fix"]) > 15, states
    assert np.diff([h[0] for h in r.display.history]).min() >= 0.5


# ------------------------------------------------------------------ the session's folder and the keep-best rule

def done(s, kind="flatten", params=None, **m):
    n = s.add(kind, params or {})
    s.finish(s.begin(n, dict(kind=kind, params=params or {}), "v"), dict(dict(found=135, of=135, folded=0, spill=0.0, placed_worst=1.0, straight=0.1, even=0.1, held_placed=0.2, edge=0.3), **m))
    return n


def test_the_best_is_the_nearest_unless_it_spills_folds_is_rejected_or_wins_by_noise(tmp_path):
    s = SE.Session(tmp_path)
    assert s.best() is None
    a = done(s, params=dict(cols=4, rows=4), placed=0.9)
    b = done(s, params=dict(cols=8, rows=8), placed=0.30)
    done(s, params=dict(cols=16, rows=16), placed=0.27)              # finer, but only by the noise
    done(s, params=dict(cols=8, rows=8), placed=0.1, spill=0.2)
    done(s, params=dict(cols=8, rows=8), placed=0.1, folded=2)
    done(s, params=dict(cols=8, rows=8), placed=0.1, found=20)
    assert s.best()["number"] == b and not SE.seen(s.best())
    assert "NOBODY HAS LOOKED" in N.table(s)
    s.review(b, "reject", "the left third is visibly bent")
    assert s.best()["number"] != b
    s.review(b, "keep", "looked again: that was the wall's own edge")
    assert s.best()["number"] == b and SE.seen(s.best()) and "looked at and kept" in N.table(s)
    assert len(list(s.runs()[1]["folder"].glob("review-*.json"))) == 2 and a


def test_a_review_needs_words_and_a_finished_run(tmp_path):
    s = SE.Session(tmp_path)
    n = done(s, placed=0.5)
    for args in ((n, "keep", "ok"), (99, "keep", "it looks straight"), (n, "maybe", "it looks straight")):
        with pytest.raises(ValueError):
            s.review(*args)


def test_a_session_folder_may_not_lie_in_a_repository(tmp_path):
    (tmp_path / ".git").mkdir()
    with pytest.raises(ValueError, match="repository"):
        SE.outside_any_repo(tmp_path / "a" / "b")
    with pytest.raises(ValueError, match="repository"):
        SE.outside_any_repo(ROOT / "rig")


# ------------------------------------------------------------------ the night

def kit_of(r, cam):
    return N.Kit(cam.light, r.camera, r.clock, cam, sim.draw_flat_card, "test")


def guard(s, r, until=1e9, **kw):
    return N.Guard(s, r.clock, until, r.display, **dict(dict(temperature=lambda: None, free_gb=lambda: 100.0), **kw))


def test_a_night_in_the_simulated_room(tmp_path, capsys):
    r, cam = rig()
    s = SE.Session(tmp_path)
    s.add("scan")
    s.add("scan")
    s.add("flatten", dict(cols=1, rows=1))
    s.add("flatten", dict(cols=8, rows=8), "a grid")
    s.add("flatten", dict(cols=99))
    s.add("scan", dict(average="many"))
    end = N.work(s, kit_of(r, cam), guard(s, r), stay=False, log=lambda w: None)
    assert end.kind == "done" and not s.waiting()
    runs = {x["number"]: x for x in s.runs()}
    with capsys.disabled():
        print("\n" + N.table(s))
    assert runs[2]["metrics"]["repeat_median"] < 0.15 and "failed" in runs[5]["metrics"] and "failed" in runs[6]["metrics"]
    assert s.best()["number"] == 4 and runs[4]["metrics"]["placed"] < 0.35 and "doubt" not in runs[4]["metrics"]
    for f in ("test_dots.jpg", "held_dots.jpg", "white.jpg", "grid.jpg", "warp.json", "experiment.json"):
        assert (runs[4]["folder"] / f).is_file(), f
    assert json.loads((runs[4]["folder"] / "experiment.json").read_text())["code"] == "test"
    assert r.display.b.max() == 0, "the wall is black at the end"


@pytest.mark.parametrize("why, how", [
    ("time", dict(until=20.0)), ("asked", None), ("display", dict(event="display_gone")), ("camera", dict(event="camera_gone")),
    ("disk", dict(free_gb=lambda: 1.0)), ("hot", dict(temperature=lambda: 90.0))])
def test_what_ends_a_night_leaves_the_wall_black_and_the_work_to_be_resumed(tmp_path, why, how):
    how = dict(how or {})
    ev = how.pop("event", None)
    r, cam = rig(events=[{"kind": ev, "from": 25.0}] if ev else [])
    s = SE.Session(tmp_path)
    s.add("scan")
    if why == "asked":
        (tmp_path / "STOP").write_text("x")
    end = N.work(s, kit_of(r, cam), guard(s, r, **how), stay=False, log=lambda w: None)
    assert end.kind == why, end
    assert len(s.waiting()) == 1 and s.crashes(1) == 0 and SE.read_json(tmp_path / "state.json")["why"] == why
    if why != "display":
        assert r.display.b.max() == 0


def test_a_crash_is_set_aside_resumed_and_after_two_left_out(tmp_path, monkeypatch):
    r, cam = rig()
    s = SE.Session(tmp_path)
    n, m = s.add("scan"), s.add("flatten")

    def boom(kit, session, params, folder):
        (folder / "half.txt").write_text("half done")
        raise RuntimeError("driver fell over")
    monkeypatch.setitem(N.KINDS, "scan", boom)
    monkeypatch.setitem(N.KINDS, "flatten", lambda *a: dict(placed=1.0, placed_worst=1, straight=1, even=1, held_placed=1, edge=1, spill=0.0, found=1, of=1))
    for k in range(2):
        with pytest.raises(RuntimeError):
            N.work(s, kit_of(r, cam), guard(s, r), stay=False, log=lambda w: None)
    assert s.crashes(n) == 1 and [w[0] for w in s.waiting()] == [n, m]
    assert N.work(s, kit_of(r, cam), guard(s, r), stay=False, log=lambda w: None).kind == "done"
    runs = {x["number"]: x["metrics"] for x in s.runs()}
    assert "crashed" in runs[n]["failed"] and runs[m]["placed"] == 1.0
    assert (tmp_path / "runs" / f"{n:04d}-scan.crashed-1" / "half.txt").is_file() and (tmp_path / "runs" / f"{n:04d}-scan.crashed-2" / "half.txt").is_file()


def test_it_cools_down_and_goes_on(tmp_path):
    r, cam = rig()
    s, seen = SE.Session(tmp_path), []

    def temperature():
        seen.append(1)
        return 88.0 if len(seen) < 4 else 70.0
    g = guard(s, r, temperature=temperature)
    g()
    assert len(seen) == 4 and 30 < r.clock.now() < 120 and "cool" in (tmp_path / "log.txt").read_text()


class FakeTime:
    def __init__(self):
        self.t = 1000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeProc:
    def __init__(self, clock, runs_s, code):
        self.clock, self.end, self.code, self.returncode = clock, clock.t + runs_s, code, None

    def poll(self):
        if self.returncode is None and self.clock.t >= self.end:
            self.returncode = self.code
        return self.returncode

    def kill(self):
        self.returncode = -9

    def wait(self, t=None):
        return self.returncode


def test_the_supervisor_restarts_a_crash_ends_a_hang_and_gives_up_in_the_end(tmp_path, monkeypatch):
    s = SE.Session(tmp_path)

    def go(plan, seconds=36000):
        (tmp_path / "state.json").unlink(missing_ok=True)
        clock, started = FakeTime(), []

        def start():
            started.append(clock.t)
            return FakeProc(clock, *plan[min(len(started), len(plan)) - 1])
        return N.supervise(s, start, seconds, clock=clock, log=lambda w: None), len(started), clock.t - 1000
    assert go([(50, 1), (50, 0)])[:2] == (0, 2)
    assert go([(50, 3)])[:2] == (3, 1)                                 # a reason to stop is not a crash
    assert go([(50, 1)])[:2] == (N.EXIT_STOP, N.MAX_CRASHES)
    code, n, t = go([(1e9, 0), (10, 0)])                              # no heartbeat: a hang
    assert (code, n) == (0, 2) and t < 400
    monkeypatch.setattr(SE, "read_json", lambda *a: dict(beat=1e12))
    code, n, t = go([(1e9, 0)], seconds=600)                          # alive, but deaf to the clock
    assert (code, n) == (N.EXIT_STOP, 1) and 600 < t < 720


def test_until_is_the_next_such_time_on_the_clock():
    now = time.mktime((2026, 1, 5, 23, 30, 0, 0, 0, -1))
    assert N.seconds_until("06:30", now) == 7 * 3600 and N.seconds_until("23:45", now) == 900
    with pytest.raises(ValueError):
        N.seconds_until("half past six")


# ------------------------------------------------------------------ the real devices, without any

def screen(i, name, x, w=1280, h=800):
    return D.Screen(i, name, x, 0, w, h, 60.0, (w, h))


def test_the_projector_is_never_the_only_screen():
    laptop = screen(0, "Laptop", 0, 1920, 1080)
    with pytest.raises(Stop, match="only one screen"):
        D.choose_screen([laptop])
    assert D.choose_screen([laptop, screen(1, "BenQ PJ", 1920)]).index == 1
    two = [laptop, screen(1, "DELL", 1920), screen(2, "BenQ PJ", 3200)]
    assert D.choose_screen(two).index == 2 and D.choose_screen(two, "dell").index == 1 and D.choose_screen(two, "0").index == 0
    with pytest.raises(Stop, match="--display"):
        D.choose_screen([laptop, screen(1, "DELL", 1920), screen(2, "LG", 3200)])


def test_a_camera_is_chosen_only_when_it_is_clear_which():
    assert D.choose_camera(["Integrated Camera"]) == (0, "Integrated Camera")
    assert D.choose_camera(["Integrated Camera", "HD Pro Webcam"]) == (1, "HD Pro Webcam")
    assert D.choose_camera(["A cam", "B cam"], "b cam")[0] == 1
    for names, want in ((["A cam", "B cam"], None), ([], None), (["A cam"], "x")):
        with pytest.raises(Stop):
            D.choose_camera(names, want)


def test_camera_names_come_from_ffmpegs_list_without_opening_one():
    text = b'[dshow] "Integrated Camera" (video)\n[dshow]   Alternative name "@device_pnp"\n[dshow] "USB Cam" (none)\n[dshow] "Microphone" (audio)\n'
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, b"", text)
    assert D.camera_names(run) == ["Integrated Camera", "USB Cam"] and "-list_devices" in calls[0]


class Cap:
    """A driver that takes some settings, ignores others, and stops after `n` pictures."""

    def __init__(self, n=1000, takes=()):
        self.n, self.takes, self.v = n, takes, {}

    def read(self):
        time.sleep(0.005)
        self.n -= 1
        img = np.zeros((48, 64, 3), np.uint8)
        img[..., 0] = 200                                              # blue, as OpenCV orders it
        return (True, img) if self.n > 0 else (False, None)

    def set(self, p, v):
        if p in self.takes:
            self.v[p] = v
        return p in self.takes

    def get(self, p):
        return self.v.get(p, 0.0)

    def release(self):
        self.gone = True


def test_the_webcam_gives_rgb_says_what_it_could_lock_and_reports_its_end():
    import cv2
    cap = Cap(60, takes=(cv2.CAP_PROP_AUTO_EXPOSURE, cv2.CAP_PROP_EXPOSURE))
    cam = D.WebCamera(0, opener=lambda *a: cap)
    try:
        a, b = cam.read(), cam.read()
        assert a.img[0, 0].tolist() == [0, 0, 200] and b.t >= a.t and tuple(cam.size) == (64, 48)
        got = cam.lock()
        assert got["exposure"] == "locked" and got["white_balance"] == "not offered"
        assert cam.exposure(+1) and cap.v[cv2.CAP_PROP_EXPOSURE] == D.EXPOSURE_START + 1
        for _ in range(8):
            cam.exposure(+1)
        assert cap.v[cv2.CAP_PROP_EXPOSURE] == D.EXPOSURE_MAX
        with pytest.raises(Stop, match="stopped sending"):
            for _ in range(200):
                cam.read(timeout=5.0)
    finally:
        cam.close()
    assert cap.gone


def test_a_camera_that_cannot_be_opened_is_a_reason_not_a_crash():
    def opener(*a):
        raise RuntimeError("camera 0 could not be opened (in use, unplugged or blocked in privacy settings)")
    with pytest.raises(Stop, match="in use"):
        D.WebCamera(0, opener=opener)


# ------------------------------------------------------------------ the command

def rig_cmd(*a, **kw):
    return subprocess.run([sys.executable, "-m", "stage.rig", *a], cwd=ROOT, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, **kw)


def test_nothing_opens_until_somebody_agreed(tmp_path):
    p = rig_cmd("check", "--session", str(tmp_path / "s"))
    assert p.returncode == 2 and "sensitive to flashing light" in p.stdout and not (tmp_path / "s").exists()


def test_the_command_queues_reviews_and_reports(tmp_path):
    s = str(tmp_path / "s")
    assert rig_cmd("add", "flatten", "--set", "cols=10", "--set", "rows=6", "--why", "finer across", "--session", s).stdout.strip() == "queued as 0001"
    assert SE.Session(s).waiting()[0][1]["params"] == dict(cols=10, rows=6)
    p = rig_cmd("status", "--session", s)
    assert "waiting: 1" in p.stdout and "no usable mapping yet" in p.stdout
    p = rig_cmd("review", "1", "keep", "it looks straight", "--session", s)
    assert p.returncode == 1 and "no complete run 1" in p.stderr
    p = rig_cmd("run", "--sim", "flat", "--session", s)
    assert p.returncode == 1 and "say when to stop" in p.stderr
    assert "repository" in rig_cmd("status", "--session", str(ROOT / "x")).stderr
