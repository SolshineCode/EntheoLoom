"""Live hands: the recognition in a process of its own. Needs OpenCV and the model file."""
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


def test_it_ends_when_stage_ends():
    code = f"import sys, time; from stage.livehands.apart import Apart; a = Apart({str(FILE)!r}); print(a.p.pid, flush=True); import os; os._exit(0)"
    r = subprocess.run([sys.executable, "-c", code], cwd=str(Path(__file__).resolve().parents[2]), capture_output=True, text=True, timeout=90)
    pid = int(r.stdout)
    gone = lambda: str(pid) not in subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout if sys.platform == "win32" else not Path(f"/proc/{pid}").exists()
    wait(gone, 10)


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
        second = d._tracker.p
        d.command(dict(on=False), "panel")
        wait(lambda: second.poll() is not None, 10)
        assert d._tracker is None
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
