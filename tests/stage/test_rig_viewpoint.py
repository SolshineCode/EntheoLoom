"""stage.rig.viewpoint: the viewer's place from a photo of the running show. The room, the picture and the photos are made up; every place is known."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.mapping import blocks as B, room as R, seen  # noqa: E402
from stage.rig import viewpoint as V  # noqa: E402
from test_stage_blocks import room_file  # noqa: E402

PLACES = [(0.05, 0.38, -0.10), (-0.35, 0.12, 0.20)]


def show(seed=4, size=(640, 360)):
    """A picture full of different shapes."""
    rnd = np.random.default_rng(seed)
    im = np.zeros((size[1], size[0], 3), np.uint8)
    for _ in range(420):
        c, p = tuple(int(v) for v in rnd.integers(40, 255, 3)), rnd.integers(0, size, 2)
        if rnd.random() < 0.5:
            cv2.circle(im, tuple(int(v) for v in p), int(rnd.integers(4, 22)), c, int(rnd.choice([-1, 2])), cv2.LINE_AA)
        else:
            cv2.fillPoly(im, [(p + rnd.integers(-24, 24, (int(rnd.integers(3, 6)), 2))).astype(np.int32)], c, cv2.LINE_AA)
    return im


def photo(shown, g, place, lens=0.75, size=(1400, 1050), dim=0.5, noise=4.0, bend=0.03, seed=0):
    """What a phone at `place` would take of it: dim, noisy, tilted, through a lens nobody told about."""
    A, (W, H) = g.axes, size
    at = place[0] * A[0] + place[1] * A[1] - place[2] * A[2]
    z = g.middle + np.array([0.03, 0.02, 0.0]) - at
    z /= np.linalg.norm(z)
    x = np.cross(z, A[1])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    a = np.radians(2.0)
    x, y = x * np.cos(a) + y * np.sin(a), -x * np.sin(a) + y * np.cos(a)
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    q = np.stack([(u - W / 2) / (lens * W), (v - H / 2) / (lens * W)], -1)
    q = q / (1 + bend * (q ** 2).sum(-1, keepdims=True))
    d = q[..., :1] * x + q[..., 1:] * y + z
    best = np.full((H, W), np.inf)
    for n, p, _, _ in g.walls:
        s = d @ n
        t = np.where(s < -1e-6, ((p - at) @ n) / np.minimum(s, -1e-6), np.inf)
        best = np.minimum(best, np.where(t > 0, t, np.inf))
    X = at + d * best[..., None]
    with np.errstate(invalid="ignore", divide="ignore"):
        px = X[..., :2] / X[..., 2:] * g.focal + np.array(g.centre)
    px = np.where(np.isfinite(px) & (X[..., 2:] > 0), px, -9).astype(np.float32)
    im = cv2.remap(shown.astype(np.float32), px[..., 0] - 0.5, px[..., 1] - 0.5, cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    return np.clip(cv2.GaussianBlur(im, (0, 0), 1.0) * dim + 7 + np.random.default_rng(seed).normal(0, noise, im.shape), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def room(tmp_path_factory):
    return B.load(room_file(tmp_path_factory.mktemp("room")))


@pytest.mark.parametrize("place", PLACES)
def test_the_place_is_found_from_nothing_but_the_photo(room, place):
    s = show()
    r = V.find(photo(s, room, place), s, room)
    assert np.linalg.norm(np.array(r["xyz"]) - place) < 0.02 and r["walls"] >= 2 and r["places"] > 60 and abs(r["focal"] / (0.75 * 1400) - 1) < 0.03
    assert any("this place only" in w for w in r["words"]) and ("above" in r["words"][0])


def test_it_says_no_rather_than_guess(room):
    s = show()
    with pytest.raises(V.NoPlace):
        V.find(photo(show(seed=9), room, PLACES[0]), s, room)                          # another picture
    with pytest.raises(V.NoPlace, match="could not be found|spots"):
        V.find(np.zeros((600, 800, 3), np.uint8) + 12, s, room)
    rows = np.zeros((360, 640, 3), np.uint8)
    rows[(np.add.outer(np.arange(360) // 24, np.arange(640) // 24) % 2) == 0] = 200
    with pytest.raises(V.NoPlace):                                                     # squares that all look alike
        V.find(photo(rows, room, PLACES[0]), rows, room)
    with pytest.raises(V.NoPlace, match="measured room"):
        V.find(photo(s, room, PLACES[0]), s, B.flat((640, 360)))


def test_through_stage_it_becomes_three_controls_and_the_photo_is_forgotten(tmp_path, room):
    st, got = R.State(), {}
    st.room_file = room_file(tmp_path)
    box = seen.Seen(st, got.update)
    data = cv2.imencode(".jpg", photo(show(), room, PLACES[0])[..., ::-1])[1].tobytes()
    with pytest.raises(ValueError, match="Hold the picture"):
        box.add_photo(data)
    box.hold()
    assert box.want and not box.api()["held"]
    box.shown, box.size, box.want = show(), (640, 360), False                          # what `capture` does on the render thread
    box.add_photo(data)
    for _ in range(600):
        if not box.api()["busy"]:
            break
        time.sleep(0.05)
    a = box.api()
    assert a["good"] is True and a["measured"] and got["room_seen"] == 1.0
    assert abs(got["room_vx"] - PLACES[0][0]) < 0.02 and abs(got["room_vy"] - PLACES[0][1]) < 0.02 and abs(got["room_vz"] - PLACES[0][2]) < 0.03
    json.dumps(a)
    with pytest.raises(ValueError):
        box.add_photo(b"no picture at all" * 40)
