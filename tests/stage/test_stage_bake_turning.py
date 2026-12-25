"""The transition whose blocks turn in their places (stage.bake.turning): every point of the picture changes once on the way in and once on the way out. No graphics card."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("cv2")
from stage.bake import turning as T  # noqa: E402
from stage.bake.flashes import Meter  # noqa: E402

SIZE, FPS, SECS = (160, 90), 30, 8.0


def stone():
    """Rough stone of uneven brightness, with a dark figure and a bright one in it."""
    rng = np.random.default_rng(2)
    p = np.repeat(np.repeat(rng.integers(90, 170, (18, 32)), 5, 0), 5, 1)[..., None] + rng.integers(-12, 12, (90, 160, 3))
    p[30:60, 50:80] = 25
    p[35:55, 90:110] = 235
    return p.clip(0, 255).astype(np.uint8)


@pytest.fixture(scope="module", params=["front", "ring"])
def film(request):
    n = int(SECS * FPS)
    return np.stack([T.picture(stone(), i / (n - 1), SECS, request.param, (0.45, 0.5)) for i in range(n)])


def turns(light, step=0.1):
    """How often each point turns from getting darker to getting brighter or back, by more than a tenth."""
    low, high, way, n = light[0].copy(), light[0].copy(), np.zeros(light[0].shape, int), np.zeros(light[0].shape, int)
    for x in light:
        low, high = np.minimum(low, x), np.maximum(high, x)
        up, down = (way != 1) & (x > low + step), (way != -1) & (x < high - step)
        down &= ~up
        n += up | down
        way[up], way[down], high[up], low[down] = 1, -1, x[up], x[down]
    return n


@pytest.mark.parametrize("behind", [0, 255])
def test_every_point_changes_at_most_twice_in_the_whole_transition(film, behind):
    a = film[..., 3:] / 255.0
    light = ((film[..., :3] * a + behind * (1 - a)) / 255.0) ** 2.2
    n = turns(light.mean(-1))
    assert n.max() <= 2 and n.mean() > 0.9, "the scene, the stone, the scene"


def test_it_comes_from_nothing_is_whole_in_the_middle_and_leaves_nothing(film):
    a = film[..., 3].reshape(len(film), -1)
    assert a[0].max() == 0 and a[-1].max() == 0
    whole = np.nonzero((a == 255).all(1))[0] / (len(film) - 1)
    assert whole[0] <= 0.42 and whole[-1] >= 0.58, "more than a second to change the scene in"
    grow = np.diff(a.astype(int).sum(1))
    assert (grow[: len(film) // 2] >= 0).all() and (grow[len(film) // 2:] <= 0).all(), "it only ever covers more, then only ever less"


def test_a_block_takes_its_time_and_stays_in_its_own_place(film):
    assert T.TAKES >= 0.8
    i, j, u, v, c = T._grid(SIZE)
    U, V = np.meshgrid(np.abs(u), np.abs(v))
    when = np.argmax(film[..., 3] > 127, 0)
    for col in (4, 10, 15):                                               # each opens from its middle outwards, within its own bounds
        for row in (2, 5, 8):
            here = (j - j.min() == row)[:, None] & (i == col)[None, :]
            middle, corner = here & (np.maximum(U, V) < 0.35), here & (np.minimum(U, V) > 0.7)
            assert when[middle].max() < when[corner].min()


def test_neighbours_have_moments_of_their_own_and_a_ring_leaves_the_heart_for_last():
    first, last = T._moments(SIZE, "ring", (0.5, 0.5))
    mid = first.shape[0] // 2, first.shape[1] // 2
    assert first[mid] < 0.1 and last[mid] > 0.9 and first[0, 0] > 0.9 and last[0, 0] < 0.1
    a, b = T._moments(SIZE, "front", (0.5, 0.5))
    assert (a == b).all() and a[0, 0] < 0.2 and a[-1, -1] > 0.8 and T.OWN >= 0.3


def test_the_bakes_own_gate_lets_it_through(film):
    m = Meter()
    for f in film:
        m.add(f)
    r = m.result(FPS, loops=False)
    assert r["safe"] and r["swings"] <= 2 and r["area"] == 0.0, r
    assert m.changes() == dict(black=2, white=2), "and it can say so in the clip's own description"


@pytest.mark.parametrize("way", ["front", "ring"])
def test_the_graphics_card_draws_the_same(way):
    moderngl = pytest.importorskip("moderngl")
    try:
        ctx = moderngl.create_standalone_context(require=330)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no OpenGL 3.3 context: {e}")
    d = T.Drawer(ctx, stone())
    for t in (0.0, 0.08, 0.2, 0.33, 0.5, 0.7, 0.9, 1.0):
        a, b = T.picture(stone(), t, SECS, way), d.picture(t, SECS, way)
        assert np.abs(a[..., 3].astype(int) - b[..., 3]).max() <= 2, t
        seen = a[..., 3] > 200
        assert not seen.any() or np.abs(a[..., :3].astype(int) - b[..., :3])[seen].mean() < 3, t
    d.release()
    ctx.release()
