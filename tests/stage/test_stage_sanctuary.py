"""The wall opens (stage.mapping.sanctuary): a hall behind the cloth, right from the seat, measured on a made-up room."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage.mapping import illusions as I, looking as L, sanctuary as S  # noqa: E402
import illusion_room as IR  # noqa: E402
from test_stage_illusions import ctx  # noqa: E402,F401

SEAT = np.array([0.35, -0.10, 0.05])


@pytest.fixture(scope="module")
def hall(ctx):  # noqa: F811
    cv2 = pytest.importorskip("cv2")
    f, what = IR.room()
    m = np.repeat(np.repeat(what["cloth"].astype(np.uint8), 2, 0), 2, 1)
    rim = np.clip(cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5), -64, 64).astype(np.float32)
    sp, win, d = I.space(f), S.window(f, rim), S.Sanctuary(ctx)

    def go(t=5.0, seat=SEAT, size=IR.SIZE, **over):
        s = dict(S.settings(win, seat, t, sway=over.pop("sway", 0.0)), **over)
        a = np.frombuffer(d.draw(sp, win, size, s).read(), np.uint8).reshape(size[1], size[0], 4)[::-1, :, :3]
        return a, s
    go.win, go.rim, go.space = win, rim, sp
    yield go
    d.release()


def px(X):
    return np.asarray(X)[:2] / X[2] * IR.FOCAL + np.array(IR.CENTRE)


def on_cloth(eye, to, f):
    """The projector pixel whose real spot, on the folds, lies on the line from the eye to a point behind the cloth."""
    P = IR.rays() * f.data[..., :1]
    q = P - eye
    way = (to - eye) / np.linalg.norm(to - eye)
    off = np.linalg.norm(q - (q @ way)[..., None] * way, axis=-1)
    y, x = np.unravel_index(np.argmin(off), off.shape)
    return np.array([(x + 0.5) * IR.STEP, (y + 0.5) * IR.STEP])


def spot_of(a):
    w = L.light(a)
    w = np.where(w > 0.5 * w.max(), w, 0)
    y, x = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    return np.array([(w * (x + 0.5)).sum(), (w * (y + 0.5)).sum()]) / w.sum()


def test_the_opening_is_found_on_the_cloth(hall):
    w = hall.win
    assert abs(w.at[2] - 0.94) < 0.012 and 0.18 < w.at[0] < 0.60 and w.into[2] > 0.99 and abs(np.linalg.norm(w.into) - 1) < 1e-6
    assert 0.12 < w.half[0] < 0.23


@pytest.mark.parametrize("n", [1, 4, 8])
def test_every_wall_of_the_hall_stands_where_the_seat_must_see_it_folds_or_not(hall, n):
    a, s = hall(bare=float(n), plants=0.0)
    w, H = hall.win, hall.win.half[0]
    deep = 0.13 + 0.28 + 0.56 * (n - 1)
    middle = w.at + w.into * deep * H + w.right * s["axis_"][0] * deep * H + w.up * s["axis_"][1] * deep * H
    want = on_cloth(SEAT, middle, hall.space.form)
    assert np.linalg.norm(spot_of(a) - want) < 3.0, (spot_of(a), want)


def test_near_things_move_more_than_far_ones_when_the_eye_moves(hall):
    move = []
    for n in (1, 3, 8):
        a, _ = hall(bare=float(n), plants=0.0)
        s = S.settings(hall.win, SEAT, 5.0, sway=0.0)
        b, _ = hall(bare=float(n), plants=0.0, eye=tuple(np.array(s["eye"]) + np.array([0.05, 0, 0])))
        move.append(spot_of(b)[0] - spot_of(a)[0])
    want, w, H, s = [], hall.win, hall.win.half[0], S.settings(hall.win, SEAT, 5.0, sway=0.0)
    for n in (1, 3, 8):                                                # where the line from each eye to the same place in the hall goes through the cloth
        deep = (0.13 + 0.28 + 0.56 * (n - 1)) * H
        there = w.at + w.into * deep + (w.right * s["axis_"][0] + w.up * s["axis_"][1]) * deep
        want.append((on_cloth(SEAT + np.array([0.05, 0, 0]), there, hall.space.form) - on_cloth(SEAT, there, hall.space.form))[0])
    assert 0 < move[0] < move[1] < move[2], "relative to the opening's edge the furthest runs along with the eye most"
    assert np.allclose(move, want, atol=3.0), (move, want)


def test_no_light_of_the_hall_falls_beside_the_cloth(hall):
    a, _ = hall(plants=0.0)
    assert a[hall.rim < -1.5].max() == 0 and a[hall.rim > 2].max() > 150


def test_it_is_a_good_picture_by_its_own_measure(hall):
    for t in (4.0, 21.0):
        (a, _), (b, _) = hall(t, sway=1.0), hall(t + 1 / 60, sway=1.0)
        assert L.darkness(a) > 0.45 and L.burnt(a) < 0.02 and L.moving(a, b) < 0.12
        ys, xs = np.nonzero(hall.rim > 4)
        s = L.scales(a[ys.min():ys.max(), xs.min():xs.max()])
        assert min(s.values()) > 0.08, s
