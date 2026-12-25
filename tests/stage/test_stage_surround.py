"""What lies just outside a mapped thing: nothing special, a border of light, or a dark margin; the inset; and what a surface is in the room.
The drawing tests need a graphics card, are small and off screen."""
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage.mapping import cutout as K, nearfield as N, surfaces as S  # noqa: E402
from test_stage_room_look import LEAF, ON, SIZE, WALL, Show, box, ctx, store  # noqa: E402,F401

ROUND = [[160 + 45 * np.cos(t), 100 + 45 * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 160, endpoint=False)]
DISC = dict(corners=box(100, 40, 220, 160), cut=dict(rings=[ROUND]), color=[1, 1, 1])
x, y = np.meshgrid(np.arange(SIZE[0]) + 0.5, np.arange(SIZE[1]) + 0.5)
R = np.hypot(x - 160, y - 100)


def test_the_fields_have_defaults_that_are_not_written_down_and_are_checked():
    st = store(WALL, DISC)
    s = st.output().set
    put = lambda **k: st.command(dict(cmd="surf", op="set", id=2, **k))
    put(surround="border", surround_width=30, surround_level=0.5, inset=2, role="object")
    assert S.surround(s.get(2)) == ("border", 30, 0.5) and s.get(2)["inset"] == 2
    put(surround="none", inset=0, role="auto", surround_level=0.8)
    assert not {"surround", "inset", "role", "surround_level"} & set(s.get(2)) and S.surround(s.get(2)) is None
    assert S.surround(dict(surround="isolated")) == ("isolated", 5.0, 0.8)
    for bad in (dict(surround="glitter"), dict(role="floor lamp"), dict(inset="much")):
        with pytest.raises(ValueError):
            put(**bad)
    put(inset=999, surround_width=1e4)
    assert s.get(2)["inset"] == S.MAX_INSET and s.get(2)["surround_width"] == S.MAX_SURROUND, "numbers are clamped, as in every other field"


def test_a_role_that_was_said_wins_over_what_is_guessed():
    st = store(WALL, DISC)
    kinds = lambda: [k for _, k, _ in N.rings(st.output().set)]
    assert kinds() == ["wall", "thing"]
    st.command(dict(cmd="surf", op="set", id=2, role="cloth"))
    assert kinds() == ["wall", "wall"]
    st.command(dict(cmd="surf", op="set", id=1, role="object"))
    assert kinds() == ["thing", "wall"]


def test_the_edge_distance_is_smooth_and_right():
    a = K.raster(dict(rings=[ROUND]), SIZE, SIZE)
    e = K.signed(a)[::-1] - (45 - R)
    near = np.abs(R - 45) < 20
    assert np.percentile(np.abs(e[near]), 99) < 0.35 and np.median(np.abs(e[near])) < 0.12


def test_an_inset_draws_the_thing_smaller_all_round(ctx):  # noqa: F811
    st = store(DISC)
    show = Show(ctx, st, grey=200)
    full = (show.frame()[..., 0] > 100).sum()
    st.command(dict(cmd="surf", op="set", id=1, inset=5))
    a = show.frame()[..., 0]
    assert abs(full - np.pi * 45 ** 2) < 40 and abs((a > 100).sum() - np.pi * 40 ** 2) < 40 and a[R > 41].max() == 0


def test_isolated_leaves_nothing_lit_beside_the_thing_and_only_there(ctx):  # noqa: F811
    st = store(WALL, DISC)
    show = Show(ctx, st)
    st.command(dict(cmd="surf", op="set", id=2, surround="isolated", surround_width=6, inset=1))
    a = show.frame()[..., 0]
    assert a[(R > 45) & (R < 50)].max() <= 2 and (a[(R > 54) & (x > 20) & (x < 300) & (y > 20) & (y < 180)] == 100).all() and (a[R < 42] == 100).all()
    b = show.frame(values=ON)[..., 0]
    assert b[(R > 45) & (R < 50)].max() <= 2 and b[(R > 60) & (x > 20) & (x < 300)].max() > 120, "also under the lines"


def test_a_border_is_light_round_the_thing_that_fades_smoothly_and_obeys_master(ctx):  # noqa: F811
    st = store(dict(WALL, content="black"), dict(DISC, content="black"))
    show = Show(ctx, st)
    st.command(dict(cmd="surf", op="set", id=2, surround="border", surround_width=30, surround_level=1.0))
    a = show.frame().astype(float)[..., 0]
    ring = lambda r: a[(R > r - 0.5) & (R < r + 0.5)]
    prof = np.array([ring(r).mean() for r in range(46, 76)])
    assert prof[0] > 215 and prof[-1] < 6 and (np.diff(prof) < 1.0).all() and np.abs(np.diff(prof, 2)).max() < 4, "it falls evenly"
    assert max(ring(r).std() for r in range(48, 74)) < 5.5, "the same all round: no jags"
    assert a[R < 43].max() == 0
    assert abs(show.frame(master=0.5)[..., 0].astype(float)[(R > 50) & (R < 60)].mean() / a[(R > 50) & (R < 60)].mean() - 0.5) < 0.05
    st.dark = True
    assert show.frame(dark=True).max() == 0


def test_a_border_round_a_plain_and_a_curved_surface(ctx):  # noqa: F811
    st = store(dict(corners=box(100, 60, 220, 140), color=[1, 1, 1], content="black"))
    show = Show(ctx, st)
    st.command(dict(cmd="surf", op="set", id=1, surround="border"))
    a = show.frame()[..., 0]
    assert a[100, 92] > 60 and a[52, 160] > 60 and a[100, 60] == 0
    st.command(dict(cmd="surf", op="warp_shape", id=1, shape="dome", amount=0.5))
    assert show.frame()[..., 0].max() > 100 and show.out.gate.error == ""


def test_in_a_running_show_a_new_shape_never_holds_up_a_frame(ctx, monkeypatch):  # noqa: F811
    from stage.mapping import surface_render as SR
    real, go, making = SR.shape_picture, threading.Event(), []

    def held_up(*a):                                # a shape is not ready until the test says so: a frame that waited would hang here
        making.append(threading.current_thread())
        assert go.wait(20), "nobody let the shape be made"
        return real(*a)
    monkeypatch.setattr(SR, "shape_picture", held_up)
    st = store(WALL, DISC)
    show = Show(ctx, st, grey=200)
    show.out.surf.later = True

    def step():
        a = show.frame()[..., 0]
        assert threading.main_thread() not in making, "a frame never makes a shape itself"
        return a
    a = step()
    assert not show.out.surf.cuts and (a[20:180, 20:300] == 200).all(), "the wall is there, the disc follows"
    go.set()
    end = time.time() + 20
    while time.time() < end and not show.out.surf.cuts:
        step()
        time.sleep(0.02)
    assert show.out.surf.cuts
    st.command(dict(cmd="surf", op="set", id=1, enabled=False))
    before = step()
    go.clear()
    st.command(dict(cmd="surf", op="shift", id=2, dx=30, dy=0))
    during = step()
    assert during.max() == 200 and during[100, 232] == 0, "the last shape is drawn until the new one is ready"
    go.set()
    while time.time() < end and (show.out.surf.shapes.busy or show.out.surf.shapes.done):
        step()
        time.sleep(0.02)
    after = step()
    assert after[100, 232] == 200 and before[100, 232] == 0


@pytest.mark.parametrize("path", ["main window", "extra window"])
@pytest.mark.parametrize("what", ["lines", "eyes", "border"])
def test_a_blackout_takes_every_light_of_our_own_and_gives_it_back_unchanged(ctx, what, path):  # noqa: F811
    st = store(WALL, DISC)
    show = Show(ctx, st, grey=0)                                            # nothing but our own light
    if what == "border":
        st.command(dict(cmd="surf", op="set", id=2, surround="border", surround_width=30))
    values = {} if what == "border" else dict(ON, room_kind=float(what == "eyes"), room_blink=0.0)

    def seen(dark):
        st.dark = dark
        a = show.frame(values=values, dark=dark)
        if path == "extra window":                                          # it draws the finished picture again by itself
            show.out.draw(show.fbo, *SIZE, 0.0)
            a = np.frombuffer(show.fbo.read(components=3), np.uint8).reshape(SIZE[1], SIZE[0], 3)[::-1].astype(int)
        return a
    before = seen(False)
    assert before.max() > 80 and seen(True).max() == 0 and np.abs(seen(False) - before).max() <= 1


def test_extra_light_lifts_a_dark_surface_and_rests_while_the_flash_limiter_is_on(ctx):  # noqa: F811
    st = store(WALL, DISC)
    show = Show(ctx, st, grey=60)
    before = show.frame()[..., 0]
    st.command(dict(cmd="surf", op="set", id=2, boost=2.5))
    a = show.frame()[..., 0]
    assert abs(a[R < 40].mean() - 255 * (1 - (1 - 60 / 255) ** 2.5)) < 2 and (a[R > 50] == before[R > 50]).all()
    st.limited = True
    assert (show.frame()[..., 0] == before).all()
    st.limited = False
    show.grey = 0
    assert show.frame().max() == 0, "black stays black"
    st.command(dict(cmd="surf", op="set", id=2, boost=1.0))
    assert "boost" not in st.outputs[0].set.surfaces[1]
    st.command(dict(cmd="surf", op="set", id=2, boost=9.0))
    assert st.outputs[0].set.surfaces[1]["boost"] == S.MAX_BOOST


def test_a_cloth_gets_one_great_eye_and_walls_get_many():
    pytest.importorskip("cv2")
    st = store(WALL)
    sset = st.outputs[0].set
    many = dict(N.places(sset, N.rings(sset), 40.0, 28))[1]
    st.command(dict(cmd="surf", op="set", id=1, role="cloth"))
    one = dict(N.places(sset, N.rings(sset), 40.0, 28))[1]
    assert len(many) > 12 and len(one) == 1 and one[0][2] > 3 * many[0][2] and abs(one[0][0] - 0.5) < 0.05 and abs(one[0][1] - 0.5) < 0.05
