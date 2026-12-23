"""Live hands, the tracker: on made-up pictures of Stage's own sculpted hand (hand_pictures), whose true pose is known. Needs OpenCV and the model file; without the file only the
arithmetic is tested."""
import hashlib
import io
import os

import numpy as np
import pytest

from stage.livehands import model as M, track as T

cv2 = pytest.importorskip("cv2")
FILE = os.environ.get("ENTHEOLOOM_HAND_MODEL") or M.find()
needs_model = pytest.mark.skipif(not FILE, reason="the hand model file is not here (python -m stage.livehands.model)")


@pytest.fixture(scope="module")
def tracker():
    t = T.Tracker(M.read(FILE))
    t._clock = lambda: 0.0                                             # a quick computer, however busy this one is: the hands are not taken in turns
    return t


def test_the_first_network_looks_at_2016_places():
    a = T.anchors()
    assert a.shape == (2016, 2) and a.min() > 0 and a.max() < 1 and np.allclose(a[0], 0.5 / 24) and np.allclose(a[-1], 1 - 0.5 / 12)


@pytest.mark.parametrize("deg", [0, 40, -120, 179])
def test_the_square_turns_and_moves_with_the_hand(deg):
    p = np.random.default_rng(3).normal(0, 30, (21, 3)) + 300
    a = np.radians(deg)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    q = p.copy()
    q[:, :2] = p[:, :2] @ r.T + (50, -20)
    s0, s1 = T.from_points(p), T.from_points(q)
    assert np.allclose(r @ s0[:2] + (50, -20), s1[:2], atol=1e-6) and s1[2] == pytest.approx(s0[2])
    assert np.cos(s1[3] - s0[3] - a) == pytest.approx(1)


def test_a_foreign_file_is_refused(tmp_path):
    f = tmp_path / M.NAME
    f.write_bytes(b"x" * 100)
    with pytest.raises(ValueError, match="wrong size"):
        M.read(f)
    f.write_bytes(b"\0" * M.SIZE)
    with pytest.raises(ValueError, match="wrong checksum"):
        M.read(f)


def test_what_is_fetched_is_checked_and_nothing_wrong_is_left(tmp_path, monkeypatch):
    good = b"hand" * 1000
    monkeypatch.setattr(M, "SIZE", len(good))
    monkeypatch.setattr(M, "SHA256", hashlib.sha256(good).hexdigest())
    for bad in (good[:-1], good + b"x", b"head" * 1000):
        with pytest.raises(ValueError):
            M.fetch(tmp_path / "m" / M.NAME, opener=lambda u, timeout: io.BytesIO(bad))
        assert list((tmp_path / "m").iterdir()) == []
    assert M.fetch(tmp_path / "m" / M.NAME, opener=lambda u, timeout: io.BytesIO(good)).read_bytes() == good


def test_the_command_asks_first(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "HERE", tmp_path / M.NAME)
    monkeypatch.setattr(M, "fetch", lambda dest: pytest.fail("loaded without a yes"))
    said = []
    assert M.main([], ask=lambda q: "", say=said.append) == 1
    assert "7.8 MB" in " ".join(said) and M.URL in " ".join(said)


@needs_model
@pytest.mark.parametrize("name", ["open", "point", "rest", "fist"])
def test_both_hands_are_found_with_their_sides_and_places(tracker, name):
    import hand_pictures as P
    img = P.picture([(P.POSES[name], "right", P.PALM, (0.3, 0.85), 0.6), (P.POSES[name], "left", P.PALM, (0.7, 0.85), 0.6)])
    tracker.forget()
    for i in range(3):
        got = {h.side: h for h in tracker.see(img, i / 30)}
    assert set(got) == {"left", "right"}
    for side, x in (("right", 0.3), ("left", 0.7)):
        assert abs(got[side].picture[0] - (x, 0.85)).max() < 0.07
        assert 0.6 / 19.5 * 0.6 < got[side].size < 0.6 / 19.5 * 1.6


@needs_model
def test_a_picture_without_hands_and_a_dark_one(tracker):
    import hand_pictures as P
    tracker.forget()
    assert tracker.see(P.picture([]), 0.0) == []
    assert tracker.see(np.zeros((360, 640, 3), np.uint8), 0.1) == [] and tracker.bright < T.DARK


THEIRS = """
import json, sys
import numpy as np, mediapipe as mp
sys.path.insert(0, sys.argv[2])
from test_stage_livehands_track import both
v, base = mp.tasks.vision, mp.tasks.BaseOptions
out = []
with v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(base_options=base(model_asset_path=sys.argv[1]), num_hands=2)) as lm:
    for img in both():
        r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img[:, :, ::-1])))
        out.append({h[0].category_name.lower(): [[[p.x, p.y] for p in a], None] for h, a, b in zip(r.handedness, r.hand_landmarks, r.hand_world_landmarks)})
print("ANSWER" + json.dumps(out))
"""


def both():
    import hand_pictures as P
    return [P.picture([(pose, "right", P.PALM, (0.3, 0.85), 0.6), (pose, "left", P.turn(10, 25, 8) @ P.PALM, (0.7, 0.85), 0.55)]) for pose in P.POSES.values()]


@needs_model
def test_it_sees_what_mediapipe_sees(tracker):
    """mediapipe runs in a process of its own, with a time limit: left to Python's garbage collection its landmarker waits for itself for ever and takes the whole test run with it."""
    import importlib.util
    import json
    import subprocess
    import sys
    from pathlib import Path
    if importlib.util.find_spec("mediapipe") is None:
        pytest.skip("mediapipe is not installed: it is only needed for this comparison")
    r = subprocess.run([sys.executable, "-c", THEIRS, str(FILE), str(Path(__file__).parent)], cwd=str(Path(__file__).resolve().parents[2]), capture_output=True, text=True, timeout=180)
    answer = [x for x in r.stdout.splitlines() if x.startswith("ANSWER")]
    assert answer, r.stderr[-600:]
    compared = 0
    for img, theirs in zip(both(), json.loads(answer[0][6:]), strict=True):
        tracker.forget()
        ours = tracker.see(img, 0.0)
        for flat, _ in theirs.values():                               # matched by place: which hand it is, one single picture does not say surely, in either program
            apart = min((np.linalg.norm(h.picture - np.array(flat), axis=1).mean() for h in ours), default=9.0)
            assert apart < 0.03
            compared += 1
    assert compared >= 6                                              # of 8 hands


@needs_model
def test_a_slow_computer_takes_the_hands_in_turns_and_a_quick_one_both(tracker):
    import hand_pictures as P
    img = P.picture([(P.POSES["open"], "right", P.PALM, (0.3, 0.85), 0.6), (P.POSES["open"], "left", P.PALM, (0.7, 0.85), 0.6)])
    now = [0.0]
    cost = [0.06]
    t = T.Tracker(M.read(FILE))
    real = t._marks
    t._clock = lambda: now[0]
    t._marks = lambda *a: (now.__setitem__(0, now[0] + cost[0]), real(*a))[1]
    sides = [[h.side for h in t.see(img, i / 30)] for i in range(20)]
    assert sorted(sides[0]) == sorted(sides[1]) == ["left", "right"] and t.turns
    assert all(len(s) == 1 for s in sides[-8:]) and all(a != b for a, b in zip(sides[-8:], sides[-7:]))      # one each, every other picture
    cost[0] = 0.004
    sides = [[h.side for h in t.see(img, 1 + i / 30)] for i in range(40)]
    assert not t.turns and len(sides[-1]) == 2
