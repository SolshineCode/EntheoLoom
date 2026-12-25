"""Live hands: the recognition in a process of its own. Needs OpenCV and the model file."""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hand_pictures as P  # noqa: E402
from test_stage_livehands_desk import NoCamera, wait  # noqa: E402
from test_stage_livehands_track import FILE, needs_model  # noqa: E402

from stage.livehands import desk as D, model as M, track as T  # noqa: E402
from stage.livehands.apart import Apart  # noqa: E402

pytestmark = needs_model


@pytest.fixture(scope="module")
def pictures():
    return [P.picture([(P.POSES[k], "right", P.PALM, (0.3, 0.85), 0.55), (P.POSES[k], "left", P.PALM, (0.7, 0.85), 0.55)], size=(640, 480)) for k in ("open", "fist")]


def test_two_at_a_time_sees_what_one_after_the_other_does(pictures):
    one, two = T.Tracker(M.read(FILE)), T.Tracker(M.read(FILE), pair=True)
    one._clock = lambda: 0.0
    for i in range(4):
        a, b = ({h.side: h for h in t.see(pictures[0], i / 30)} for t in (one, two))
        assert set(a) == set(b) == {"left", "right"}
        for s in a:
            assert np.abs(a[s].points - b[s].points).max() < 0.05 and np.abs(a[s].picture - b[s].picture).max() < 1e-3


def test_a_second_hand_is_found_while_the_first_is_followed(pictures):
    t = T.Tracker(M.read(FILE), pair=True)
    alone = P.picture([(P.POSES["open"], "right", P.PALM, (0.3, 0.85), 0.55)], size=(640, 480))
    assert [h.side for h in t.see(alone, 0.0)] == ["right"]
    slow = t._palms
    t._palms = lambda bgr: (time.sleep(0.3), slow(bgr))[1]
    begin = time.monotonic()
    assert len(t.see(pictures[0], 1.0)) == 1
    n = 0
    while len(t.squares) < 2 and time.monotonic() - begin < 20:
        t.see(pictures[0], 1.1 + n / 100)
        n += 1
    assert len(t.squares) == 2 and n >= 2                              # it went on following meanwhile


def test_the_other_process_answers_as_this_one_would_and_ends_with_it(pictures):
    a, c = Apart(FILE, engine="opencv"), dict(D.DEFAULTS)
    assert a.engine == "opencv"
    try:
        people = {s: D._Person(s) for s in D.SIDES}
        D.tune(people, c["smoothing"], {})
        here = T.Tracker(M.read(FILE), pair=True)
        for i in range(3):
            seen, pushed, raw, bright, waiting = a.look(pictures[0], i / 30, c)
            mine = D.look(here, people, c["reach"], pictures[0], i / 30)[0]
            assert set(seen) == {"left", "right"} and pushed == [] and bright > 60 and waiting is None
            for s in seen:
                assert np.abs(seen[s].row - mine[s].row).max() < 1e-3 and raw[s][1].shape == (21, 3)
        left = a.look(pictures[0], 0.2, dict(c, reach=0.0))[0]["left"]
        assert abs(left.row[26] - seen["left"].row[26]) > 0.01          # settings arrive
    finally:
        p = a.p
        a.close()
    assert p.wait(5) is not None
    with pytest.raises((EOFError, OSError, ValueError, TypeError)):
        a.look(pictures[0], 1.0, c)


def gone(pid):
    """Is that very process gone? (Not only the launcher that a virtual environment puts before it.)"""
    if sys.platform == "win32":
        return f'"{pid}"' not in subprocess.run(["tasklist", "/FO", "CSV", "/NH", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
    return not Path(f"/proc/{pid}").exists()


HANG = "import stage.livehands.track as t, time; t.Quick.see = t.Tracker.see = lambda *a: time.sleep(3600)"
STAGE = """
import sys, os, threading, time
import numpy as np
from stage.livehands import desk, model
from pathlib import Path
model.HERE = Path(sys.argv[1])
class Cap:
    def read(self): time.sleep(0.03); return True, np.full((480, 640, 3), 90, np.uint8)
    def release(self): print("camera closed", flush=True)
import stage.sources.camera as c
c.cv2_opener = lambda *a: Cap()
d = desk.LiveHands(sys.argv[2])
d.command(dict(on=True), "panel")
while d._tracker is None or not d.readings and sys.argv[3] != "hang": time.sleep(0.05)
time.sleep(0.5)
if sys.argv[3] == "hang":
    while d._tracker.busy is None: time.sleep(0.05)
    time.sleep(3)
    assert d.readings == 0 and d._tracker.busy is not None, "it does not hang"
print("pid", d._tracker.pid, flush=True)
if sys.argv[3] == "end":
    d.close(); time.sleep(1.5)
elif sys.argv[3] == "crash":
    import faulthandler; faulthandler._sigsegv()
else:
    time.sleep(3600)
"""


def stage(tmp_path, how, hang=False):
    """A process that is to Live hands what Stage is. hang: its recognition never answers a picture. It runs without the launcher of a virtual environment, as the installed program does:
    that launcher ends every process below it by itself, and would hide it if ours did not."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path), str(Path(__file__).resolve().parents[2]), *(x for x in sys.path if x.endswith("site-packages"))]))
    python = getattr(sys, "_base_executable", None) or sys.executable
    if hang:
        (tmp_path / "sitecustomize.py").write_text(f"import sys\nif 'stage.livehands.apart' in ' '.join(sys.orig_argv):\n    {HANG}\n")
    p = subprocess.Popen([python, "-c", STAGE, str(FILE), str(tmp_path / "s"), how], cwd=str(Path(__file__).resolve().parents[2]), stdout=subprocess.PIPE, text=True, env=env)
    late = threading.Timer(90, p.kill)
    late.start()
    line = p.stdout.readline()
    late.cancel()
    assert line.startswith("pid "), line
    return p, int(line.split()[1])


@pytest.mark.parametrize("how", ["end", "crash"])
def test_no_process_is_left_when_stage_ends_or_crashes(tmp_path, how):
    p, pid = stage(tmp_path, how)
    out = p.communicate(timeout=60)[0]
    assert (p.returncode == 0 and "camera closed" in out) if how == "end" else p.returncode != 0
    wait(lambda: gone(pid), 10)


def test_no_process_is_left_when_stage_is_killed_while_the_recognition_hangs(tmp_path):
    p, pid = stage(tmp_path, "hang", hang=True)
    assert not gone(pid)
    time.sleep(1)
    p.kill()
    wait(lambda: gone(pid), 10)


@pytest.fixture
def desk(tmp_path, pictures, monkeypatch):
    monkeypatch.setattr(M, "HERE", Path(FILE))
    closed, stop = [], threading.Event()

    class Cap:
        def read(self):
            time.sleep(0.03)
            return True, pictures[0]

        def release(self):
            closed.append(1)
    from stage.livehands.camera import Camera
    d = D.LiveHands(tmp_path, camera=(cam := Camera(None, opener=lambda *a: Cap())))
    cam.on_picture = d._picture

    def frames():
        while not stop.wait(0.02):
            d.frame(0.02)
    threading.Thread(target=frames, daemon=True).start()
    yield d, closed
    stop.set()
    d.close()


def test_switching_off_closes_the_camera_and_ends_the_process(desk):
    d, closed = desk
    d.command(dict(on=True), "panel")
    wait(lambda: d.packet()["hands"]["left"]["seen"], 60)
    assert d.packet()["engine"] in ("mediapipe", "opencv") and d.packet()["engine_says"] == D.ENGINES[d.packet()["engine"]]
    pid = d._tracker.pid
    d.command(dict(on=False), "panel")
    wait(lambda: closed and d.camera.held is None, 5)
    wait(lambda: gone(pid), 5)
    assert d.packet()["engine_says"] == "" and "closed" in d.packet()["status"]


def test_switching_off_while_it_starts_leaves_nothing(desk):
    d, closed = desk
    made = []
    real = d._make
    d._make = lambda: (made.append(real()), made[-1])[1]
    d.command(dict(on=True), "panel")
    wait(lambda: d._box is not None or closed or d.camera.pictures, 10)
    d.command(dict(on=False), "panel")
    wait(lambda: closed and (not made or gone(made[0].pid)) and d._tracker is None, 60)
    time.sleep(0.5)
    assert d._tracker is None and all(gone(x.pid) for x in made)


def test_a_recognition_that_hangs_is_ended_on_its_own_and_by_switching_off(desk, monkeypatch):
    from stage.livehands import apart
    d, _ = desk
    d.command(dict(on=True), "panel")
    wait(lambda: d.packet()["hands"]["left"]["seen"], 60)
    first = d._tracker
    monkeypatch.setattr(apart, "_take", lambda f, real=apart._take: (time.sleep(0.01), real(f))[1])
    suspend(first.pid)                                                # it does not answer any more
    monkeypatch.setattr(apart, "HANGS_S", 1.0)
    wait(lambda: gone(first.pid), 20)
    wait(lambda: d._tracker is not None and d._tracker is not first and d.packet()["hands"]["left"]["seen"], 60)
    monkeypatch.setattr(apart, "HANGS_S", 3600.0)
    second = d._tracker
    suspend(second.pid)
    time.sleep(0.3)
    d.command(dict(on=False), "panel")
    wait(lambda: gone(second.pid), 5)


def suspend(pid):
    if sys.platform != "win32":
        import signal
        return os.kill(pid, signal.SIGSTOP)
    import ctypes
    from ctypes import wintypes
    k, n = ctypes.WinDLL("kernel32"), ctypes.WinDLL("ntdll")
    k.OpenProcess.restype = wintypes.HANDLE
    h = k.OpenProcess(0x0800, False, pid)
    n.NtSuspendProcess.argtypes = [wintypes.HANDLE]
    assert h and n.NtSuspendProcess(h) == 0


def test_the_process_apart_opens_no_camera():
    code = (Path(__file__).resolve().parents[2] / "stage" / "livehands" / "apart.py").read_text("utf-8")
    assert "VideoCapture" not in code and "cv2_opener" not in code


def test_the_desk_works_with_it_lives_through_its_end_and_closes_it(tmp_path, pictures, monkeypatch):
    monkeypatch.setattr(M, "HERE", Path(FILE))
    d = D.LiveHands(tmp_path, camera=NoCamera())
    stop = threading.Event()

    def feed():
        while not stop.wait(0.05):
            d._picture(pictures[0], time.monotonic())
    th = threading.Thread(target=feed, daemon=True)
    th.start()
    try:
        d.command(dict(on=True), "panel")
        wait(lambda: d.packet()["hands"]["left"]["seen"] and d.packet()["hands"]["right"]["seen"], 60)
        first = d._tracker.p
        first.kill()                                                   # it falls over: a new one takes its place
        wait(lambda: d._tracker is not None and d._tracker.p is not first and d.packet()["hands"]["left"]["seen"], 60)
        second, died = d._tracker.p, d._died
        d.command(dict(on=False), "panel")
        wait(lambda: second.poll() is not None, 10)
        wait(lambda: d._tracker is None, 5)
        assert d._died == died                                         # that was no accident
    finally:
        stop.set()
        d.close()


def test_a_wrong_model_file_is_said(tmp_path):
    (tmp_path / "x.task").write_bytes(b"no")
    with pytest.raises(RuntimeError, match="wrong size"):
        Apart(tmp_path / "x.task")


@pytest.mark.parametrize("light", [1.0, 0.3])
def test_the_quicker_engine_sees_the_same_hands(light):
    import importlib.util
    if importlib.util.find_spec("mediapipe") is None:
        pytest.skip("mediapipe is not installed: OpenCV does it")
    img = P.picture([(P.POSES["open"], "right", P.PALM, (0.3, 0.85), 0.55), (P.POSES["point"], "left", P.PALM, (0.7, 0.85), 0.55)], size=(640, 480), light=light)
    c, got = dict(D.DEFAULTS), {}
    for engine in ("", "opencv"):
        a = Apart(FILE, engine=engine)
        try:
            assert a.engine == (engine or "mediapipe")
            for i in range(12):
                seen = a.look(img, 5 + i / 30, c)[0]
            got[a.engine] = seen
        finally:
            a.close()
    assert set(got["mediapipe"]) == set(got["opencv"]) == {"left", "right"}
    for s in ("left", "right"):
        m, o = got["mediapipe"][s], got["opencv"][s]
        assert np.linalg.norm(m.points - o.points, axis=1).mean() < 0.02 and np.abs(np.array(m.at) - o.at).max() < 0.02 and m.gesture == o.gesture == ("open" if s == "right" else "point")
