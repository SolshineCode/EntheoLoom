"""Live hands: what an independent review found, one test each, so that it stays mended."""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hand_pictures as P  # noqa: E402
from test_stage_livehands_desk import NoCamera, Rig, hand, wait  # noqa: E402

from stage.livehands import camera as C, desk as D, moves as V, signs as S  # noqa: E402


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def test_the_render_thread_never_waits_for_the_hands_thread(rig, monkeypatch):
    rig.on().go(0.3, [hand(P.POSES["open"])])
    inside, go_on = threading.Event(), threading.Event()
    real = D.R.fit
    monkeypatch.setattr(D.R, "fit", lambda *a, **k: (inside.set(), go_on.wait(10), real(*a, **k))[2])
    th = threading.Thread(target=rig.d.read, args=(rig.tr, np.zeros((4, 4, 3), np.uint8), rig.t + 0.03))
    th.start()
    try:
        assert inside.wait(5)
        done = threading.Event()
        threading.Thread(target=lambda: (rig.d.frame(1 / 60), rig.d.signals(), rig.d.packet(), rig.d.view(), rig.d.live(1), done.set())).start()
        assert done.wait(3), "a frame waited for a reading"
    finally:
        go_on.set()
        th.join()


@pytest.mark.parametrize("every", [2, 12, 20, 24, 28, 40])
def test_a_held_fist_counts_once_however_few_readings_there_are(rig, every):
    """every: frames between two readings; on a slow computer that takes the hands in turns they are far apart."""
    rig.d.command(dict(trigger=dict(gesture="fist", do="next")), "panel")
    rig.on()
    rig.tr.hands = [hand(P.POSES["fist"])]
    for i in range(480):
        rig.t += 1 / 60
        if i % every == 0:
            rig.d.read(rig.tr, np.zeros((4, 4, 3), np.uint8), rig.t)
        rig.got += rig.d.frame(1 / 60)
    assert [x[1] for x in rig.got if x[2]] == ["fist"]
    assert rig.d.live(1)[1] > 0.95                                     # and it does not let go in between


HUGE = int("9" * 401)


@pytest.mark.parametrize("bad", [dict(references=dict(left=dict(open=[[HUGE]], none=1, fist=1, touch=1))), dict(references=[HUGE]), dict(smoothing=HUGE), dict(camera=HUGE),
                                 dict(triggers=[dict(gesture="fist", do="column", column=HUGE)]), dict(triggers=HUGE), [HUGE], HUGE, "x"])
def test_no_settings_file_keeps_stage_from_starting(tmp_path, bad):
    from stage.settings import Settings
    (tmp_path / "settings.json").write_text(json.dumps(dict(livehands=bad, launch_unit="beat")))
    s = Settings(tmp_path / "settings.json", log=lambda m: None)
    assert s.get("launch_unit") == "beat"
    assert D.LiveHands(tmp_path, kept=s.get("livehands"), camera=NoCamera()).c["mode"] == "follow"


def test_what_a_person_records_and_has_recorded_is_theirs(rig, tmp_path):
    rig.on()
    rig.d.command(dict(record="mine"), "panel")
    rig.go(1.0, [hand(P.POSES["open"])])
    for c in (dict(record="theirs"), dict(record=False)):
        for who in ("agent", "assistant", None):
            with pytest.raises(ValueError, match="theirs"):
                rig.d.command(c, who)
    rig.go(1.0)
    rig.d.command(dict(record=False), "panel")
    kept = (tmp_path / "hand_moves" / "mine.npz").read_bytes()
    with pytest.raises(ValueError, match="another name"):
        rig.d.command(dict(record="mine"), "agent")
    rig.d.command(dict(record="theirs"), "agent")
    rig.go(1.0)
    rig.d.command(dict(record=False), "agent")
    assert rig.d.packet()["moves"] == ["mine", "theirs"] and (tmp_path / "hand_moves" / "mine.npz").read_bytes() == kept


@pytest.mark.parametrize("mode", ["free", "follow"])
def test_nobody_else_closes_the_camera_while_a_hand_is_in_front_of_it(rig, mode):
    rig.d.command(dict(mode=mode), "panel")
    rig.on().go(0.5, [hand(P.POSES["open"])])
    for who in ("agent", None):
        with pytest.raises(ValueError, match="go first"):
            rig.d.command(dict(on=False), who)
    rig.go(2.0, [])
    rig.d.command(dict(on=False), "agent")
    assert not rig.d.on


def test_who_does_not_say_who_they_are_may_do_what_an_ai_may(rig):
    rig.on().go(0.5, [hand(P.POSES["open"])])
    for c in (dict(mode="free"), dict(smoothing=1.0), dict(delete="x"), dict(check="start"), dict(reference="forget"), dict(on=False), dict(mirror=False)):
        with pytest.raises(ValueError):
            rig.d.command(c, None)
    assert rig.d.c["mode"] == "follow" and rig.d.on


def test_an_ai_leaves_a_persons_gestures_alone_and_its_own_are_marked(rig):
    rig.d.command(dict(trigger=dict(gesture="fist", do="cast")), "panel")
    for do in ("next", "none"):
        with pytest.raises(ValueError, match="a person has set"):
            rig.d.command(dict(trigger=dict(gesture="fist", do=do)), "agent")
    rig.d.command(dict(trigger=dict(gesture="open", do="next")), "agent")
    t = {x["gesture"]: x for x in rig.d.packet()["triggers"]}
    assert t["open"]["ai"] is True and "ai" not in t["fist"]
    assert D.clean_kept(json.loads(json.dumps(rig.kept[-1])))["triggers"] == rig.d.c["triggers"]
    rig.d.command(dict(trigger=dict(gesture="open", do="cast")), "agent")      # its own it may change
    rig.d.command(dict(trigger=dict(gesture="open", do="none")), "panel")
    with pytest.raises(ValueError):
        rig.d.command(dict(trigger=dict(gesture="two", do="cast", ai=False)), "agent")


@pytest.mark.parametrize("write", [lambda f: f.write_bytes(b"PK\x03\x04junk"), lambda f: f.write_text("9" * 401), lambda f: f.write_text("[" * 100000),
                                   lambda f: np.savez_compressed(f, version=1, rate=30, rows=np.zeros((40, 2, V.WIDTH)) + np.nan, there=np.ones((40, 2))),
                                   lambda f: np.savez_compressed(f, version=1, rate=30, rows=np.zeros((40, 3)), there=np.ones((40, 2))),
                                   lambda f: np.savez_compressed(f, version=1, rate=30, rows=np.zeros((3000000, 2)), there=np.ones((40, 2)))])
def test_a_bad_movement_file_is_said_and_nothing_seems_to_play(tmp_path, write):
    (tmp_path / "hand_moves").mkdir()
    write(tmp_path / "hand_moves" / "bad.npz")
    rig = Rig(tmp_path)
    rig.d.command(dict(play="bad"), "panel")
    rig.go(0.1)
    p = rig.d.packet()
    assert p["playing"] is None and "not a movement" in p["status"]


def test_a_file_error_is_said_for_a_while_without_a_path(rig, monkeypatch):
    rig.on().go(0.2, [hand(P.POSES["open"])])

    def full(self, move):
        raise OSError(28, "No space left on device", r"C:\Users\somebody\hand_moves\a.part")
    monkeypatch.setattr(V.Shelf, "save", full)
    rig.d.command(dict(record="a"), "panel")
    rig.go(1.0)
    rig.d.command(dict(record=False), "panel")
    assert "No space left" in rig.d.packet()["status"] and "Users" not in json.dumps(rig.d.packet())
    rig.go(16)
    assert "hand" in rig.d.packet()["status"] and "space" not in rig.d.packet()["status"]


def test_the_render_thread_does_not_add_a_recording_up(tmp_path):
    jobs = []
    rig = Rig(tmp_path, job=jobs.append)
    rig.on()
    rig.d.command(dict(record="long"), "panel")
    rig.go(20.0, [hand(P.POSES["open"])], fps=120, rate=10)
    assert len(rig.d.recorder.t) < 20 * 38                            # kept at the rate of the file, not of the window
    before = time.perf_counter()
    rig.d.command(dict(record=False), "panel")
    assert time.perf_counter() - before < 0.02 and len(jobs) == 1
    jobs[0]()
    assert rig.d.names == ["long"]


BOTH = [dict(on=False, record="x"), dict(on=False, check="start"), dict(on=False, record="x", check="start"), dict(mode="free", play="nothing there"), dict(smoothing=0.1, reference="use"),
        dict(mirror=False, trigger=dict(gesture="fist", do="column"))]


@pytest.mark.parametrize("n", range(len(BOTH)))
def test_a_command_with_one_bad_part_changes_nothing_at_all(rig, n):
    rig.on().go(0.3, [hand(P.POSES["open"])])
    before = json.dumps(rig.d.packet())
    with pytest.raises(ValueError):
        rig.d.command(BOTH[n], "panel")
    assert json.dumps(rig.d.packet()) == before and rig.d.recorder is None and rig.d.check is None


def test_the_camera_can_go_off_and_the_recording_be_kept_with_one_command(rig):
    rig.on()
    rig.d.command(dict(record="one"), "panel")
    rig.go(1.0, [hand(P.POSES["open"])])
    rig.d.command(dict(on=False, record=False), "panel")
    assert not rig.d.on and rig.d.names == ["one"]


def test_a_hand_that_is_not_followed_starts_nothing(rig):
    rig.d.command(dict(follow="right"), "panel")
    rig.d.command(dict(trigger=dict(gesture="fist", do="next")), "panel")
    rig.on().go(1.0, [hand(P.POSES["fist"], "left")])
    assert rig.got == []
    rig.go(1.0, [hand(P.POSES["fist"], "right"), hand(P.POSES["fist"], "left")])
    assert [(x[0], x[1]) for x in rig.got] == [("right", "fist")]


# ------------------------------------------------------------------ the camera

class Slow:
    """A camera that takes its time to read, and says when it is really closed."""

    def __init__(self, log):
        self.log = log
        log.append("open")

    def read(self):
        time.sleep(0.4)
        return True, np.zeros((4, 4, 3), np.uint8)

    def release(self):
        self.log.append("close")


def test_the_scan_waits_until_the_camera_is_really_closed(tmp_path):
    from stage.engine import Engine
    log = []
    cam = C.Camera(lambda b, t: None, opener=lambda *a: Slow(log))
    try:
        cam.start(0)
        wait(lambda: cam.held == 0 and log)
        cam.stop()
        fake = type("E", (), dict(_performing=lambda s: "", livehands=type("L", (), dict(on=False, camera=cam))()))()
        assert "uses a camera" in Engine._scan_waits(fake)
        wait(lambda: cam.held is None)
        assert log == ["open", "close"] and Engine._scan_waits(fake) == ""
    finally:
        cam.close()


def test_a_camera_clip_that_goes_by_the_cameras_name_shares_it_too():
    log, got, asked = [], [], []

    def names():
        asked.append(1)
        return [(0, "Integrated Camera"), (1, "Another")]
    cam = C.Camera(lambda b, t: got.append(1), opener=lambda *a: Slow(log), names=names)
    try:
        cam.start(0)
        wait(lambda: got)
        assert not asked
        cam.claim("other", "Another")
        assert log == ["open"]
        cam.claim("src", "Integrated Camera")
        assert log == ["open", "close"] and cam.held is None
        n = len(got)
        cam.offer("src", np.zeros((4, 4, 3), np.uint8))
        cam.offer("other", np.zeros((4, 4, 3), np.uint8))
        assert len(got) == n + 1 and cam.shared
    finally:
        cam.close()


def test_looking_up_a_name_never_holds_the_render_thread():
    go_on, asked, log = threading.Event(), threading.Event(), []

    def names():
        asked.set()
        go_on.wait(10)
        return [(0, "Integrated Camera")]
    cam = C.Camera(lambda b, t: None, opener=lambda *a: Slow(log), names=names)
    cam.claim("clip", "Integrated Camera")                            # nothing is wanted yet: nothing is looked up
    assert not asked.is_set()
    try:
        cam.start(0)
        assert asked.wait(5)
        t = time.perf_counter()
        _ = cam.silent, cam.on, cam.held                              # what a frame asks
        cam.stop()
        cam.start(0)
        assert time.perf_counter() - t < 0.2 and cam.held is None
        go_on.set()
        for _ in range(5):                                            # also when its thread is already waiting
            cam.stop()
            time.sleep(0.05)
            cam.start(0)
            time.sleep(0.1)
            assert log == [] and cam.held is None                     # the clip has it
    finally:
        go_on.set()
        cam.close()


def test_a_shared_camera_that_goes_silent_is_said(tmp_path):
    now = [10.0]
    cam = C.Camera(lambda b, t: None, now=lambda: now[0], names=lambda: [])
    d = D.LiveHands(tmp_path, tracker=lambda: None, camera=cam, now=lambda: now[0])
    d._run = lambda: None
    cam.claim("clip", 0)
    try:
        d.command(dict(on=True), "panel")
        cam.offer("clip", np.zeros((4, 4, 3), np.uint8))
        d.readings = 1
        assert "Show your hands" in d.packet()["status"]
        now[0] += 5
        assert "sends no pictures" in d.packet()["status"]
    finally:
        d.close()


# ------------------------------------------------------------------ the app, the assistant, the MCP server

@pytest.mark.parametrize("lean", [False, True])
def test_the_app_makes_the_desk_and_not_in_lean_mode(tmp_path, lean):
    from stage import app
    from stage.settings import Settings
    from stage.sources.camera import CameraSource
    got, stack = [], []
    e = type("E", (), dict(settings=Settings(tmp_path / "s.json"), _post_job=lambda s, f: f(), _err=lambda *a: None, attach_livehands=lambda s, d: got.append(d)))()
    try:
        desk = app.attach_hands(e, tmp_path, lean, stack)
        assert (desk is None) == lean and len(got) == (not lean) and (CameraSource.hands is None) == lean and len(stack) == (0 if lean else 2)
        if desk is not None:
            desk.command(dict(smoothing=0.9), "panel")
            assert e.settings.get("livehands")["smoothing"] == 0.9
    finally:
        for _, fn, _ in reversed(stack):
            fn()
    assert CameraSource.hands is None


def test_a_gesture_that_applies_a_look_is_screened_like_the_look(monkeypatch):
    from stage import assistant as A
    seen = []
    a = A.Assistant.__new__(A.Assistant)
    monkeypatch.setattr(A.Assistant, "_screen_look", lambda self, c, scratch: seen.append(c))
    a._screen(A.check_command(dict(cmd="livehands", trigger=dict(gesture="fist", do="look", look="abc", to="layer/0"))), None)
    assert seen == [dict(cmd="look_apply", id="abc", to="layer/0")]


def test_references_with_numbers_of_any_size_are_read_or_left():
    for bad in ([HUGE], [[1e300] * 4] * 4, None, "a"):
        S.References.read(dict(open=bad, none=bad, fist=bad, touch=bad))
