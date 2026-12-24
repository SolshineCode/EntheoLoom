"""Room looks as cells of the grid: their controls, what each one remembers, and (on a graphics card) the picture the owner wants."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import effects as E  # noqa: E402
from stage.mapping import room as R, room_layers as L  # noqa: E402
from stage.mapping.room_cells import KEEP, Cells  # noqa: E402
from test_stage_room_look import SIZE, Show, ctx, store  # noqa: E402,F401


def gen(kind, **more):
    return dict({p.name: p.default for p in E.GENERATORS["room_" + kind]["params"]}, **more)


def item(kind, uid=1, much=1.0, blend="alpha", layer=0, **more):
    return L.Item(kind, dict(clip_id="gen:room_" + kind, uid=uid, gen=gen(kind, **more)), much, blend, uid, layer)


def test_a_cells_controls_are_the_room_looks_own():
    has = {c[0]: c for c in R.CONTROLS}
    for kind in L.DRAWN:
        for p in E.GENERATORS["room_" + kind]["params"]:
            c = has["room_" + p.name]
            assert p.hi == c[2] and p.lo >= c[1], (kind, p.name)
        assert "gen:room_" + kind in L.LOOKS and E.GENERATORS["room_" + kind]["label"] == L.LABELS[kind]


def test_values_put_the_place_of_the_people_and_not_the_cells():
    place = dict(room_seen=1.0, room_vx=0.2, room_vy=0.0, room_vz=0.0)
    v = L.values("blocks", dict(gen("blocks"), nonsense=5, seen=0.3), place)
    assert v["room_kind"] == 2 and v["room_seen"] == 1.0 and v["room_block"] == 0.05 and v["room_hands"] == 0.0 and "room_nonsense" not in v
    assert set(v) <= set(R.DEFAULTS)
    assert "room_hands" in L.values("hands", gen("hands", hands=1), place) and L.values("hands", gen("hands", hands=1), place)["room_hands"] == 1
    assert L.values("neon", None, place)["room_kind"] == 6


def test_each_cell_has_a_clock_of_its_own_and_is_forgotten_after_a_while():
    main = R.State()
    cells = Cells(main)
    for k in range(60):
        out = cells.frame([item("neon", 1)] + ([item("neon", 2, speed=1.0)] if k > 30 else []), 1 / 60)
    a, b = (x.source["cell"] for x in out)
    assert a is not b and a.t != b.t and a.sweeps is not b.sweeps and main.t == 0.0
    assert a.space(SIZE) is main.space(SIZE), "one room for all"
    for _ in range(KEEP + 1):
        cells.frame([item("neon", 2)], 1 / 60)
    assert set(cells.all) == {2}
    assert cells.frame([item("blocks", 2)], 1 / 60)[0].source["cell"].kind == "blocks", "another look under the same clip begins anew"


def test_the_same_clip_on_both_sides_of_a_transition_steps_once():
    cells = Cells(R.State())
    for _ in range(30):
        one = cells.frame([item("neon", 1)], 1 / 60)[0].source["cell"].t
    twice = Cells(R.State())
    for _ in range(30):
        two = twice.frame([item("neon", 1, 0.5), item("neon", 1, 0.5)], 1 / 60)[0].source["cell"].t
    assert one == two


def test_hands_come_with_the_shows_gesture_and_a_frozen_picture_stands():
    main = R.State()
    main.mudras.play(["gyan"])
    cells = Cells(main)
    for _ in range(200):
        out = cells.frame([item("hands")], 1 / 60)
    hands = out[0].source["cell"].sweeps.hands
    assert hands.on and all(o.told is not None for o in hands.each), "held, although the show's own look is off"
    x = [o.x.copy() for o in hands.each]
    cells.frame([item("hands")], 1 / 60, frozen=True)
    assert all((a == o.x).all() for a, o in zip(x, hands.each))
    assert not cells.frame([item("neon", 5)], 1 / 60)[0].source["cell"].sweeps.hands.on, "neon in a cell brings none"


# ------------------------------------------------------------------ on a graphics card

WALL = dict(corners=[[0, 0], [SIZE[0], 0], [SIZE[0], SIZE[1]], [0, SIZE[1]]])
THING = dict(corners=[[20, 60], [70, 60], [70, 150], [20, 150]], role="object")


def show_of(ctx, *surfaces, grey=200):  # noqa: F811
    st = store(*surfaces)
    show = Show(ctx, st, grey=grey)
    show.cells = st.room.cells = Cells(st.room)

    def draw(*items, frames=3, **kw):
        for _ in range(frames):
            st.room.over = show.cells.frame(items, 1 / 60, loud=0.5, sig=dict(level=0.5))
            a = show.frame(dt=1 / 60, settle=False, **kw)
            st.room.after()
        for _ in range(400):                                            # neon's shapes are worked out beside the show
            if show.out._neon is not None and show.out._neon.field is not None or not items:
                break
            import time
            time.sleep(0.01)
            a = show.frame(dt=0.0, settle=False, **kw)
        return show.frame(dt=0.0, settle=False, **kw)
    show.draw = draw
    return show


def through(show, *items):
    """The picture, where the film shows through it, and where it does not at all: told by another film."""
    a, show.grey = show.draw(*items), 40
    b, show.grey = show.draw(*items, frames=0), 200
    change = (a - b).max(-1)
    return a, change > 110, change < 12


BRICKS = dict(block=0.15, gap=0.25, depth=0.0, ripple=0.0, shape=0, strength=2.0)


def test_the_owners_picture_film_and_neon_in_the_joints_hands_over_all(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    show = show_of(ctx, WALL)
    film = show.draw()
    assert (film == 200).all()
    neon = item("neon", 1, act=0.0, size=30.0, strength=2.0)
    bricks, hands = item("blocks", 2, **BRICKS), item("hands", 3, hand_big=0.9, act=0.0, sweep=0.0)
    a, joint, solid = through(show, bricks)
    assert 0.2 < joint.mean() < 0.6 and solid.mean() > 0.35, "the film is seen through the joints and nowhere else"
    n = show.draw(neon)
    b = show.draw(neon, bricks)
    lines = np.abs(n - film).max(-1) > 40
    assert (lines & joint).sum() > 100, "there are lines to be seen in the joints"
    assert np.abs(b - n)[lines & joint].mean() < 45, "neon shines through the joints"
    assert np.abs(b - a)[solid].mean() < 6, "and not through the blocks"
    c = show.draw(neon, bricks, hands, frames=150)
    d = show.draw(neon, hands, bricks, frames=2)
    changed = np.abs(c - b).max(-1) > 40
    assert (changed & solid).mean() > 0.02, "the hands stand before the blocks"
    assert (np.abs(d - b).max(-1) > 40)[solid].mean() < (changed & solid).sum() / solid.sum() * 0.5, "and behind them when their layer is lower"
    assert show.out.ctx.error == "GL_NO_ERROR"


def test_blocks_leave_the_things_their_picture_and_blackout_is_black(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    show = show_of(ctx, WALL, THING)
    a, joint, solid = through(show, item("blocks", 2, **BRICKS))
    assert (a[70:140, 28:62] == 200).mean() > 0.98 and joint[70:140, 28:62].mean() > 0.98 and solid[:, 120:].mean() > 0.35
    show.st.dark = True
    assert show.frame(dt=0.0, settle=False, dark=True).max() == 0
    show.st.dark = False


def test_what_lies_below_hands_dims_near_them_and_only_there(ctx):  # noqa: F811
    show = show_of(ctx, WALL)
    a = show.draw(item("hands", 3, hand_big=0.7, act=0.0, sweep=0.0), frames=150)
    n = show.out._neon
    body = np.frombuffer(n.space[0].read(), np.float32).reshape(*a.shape[:2], 4)[::-1, :, 2] > 0.5
    far = lambda k: ~np.array([[body[max(y - k, 0):y + k + 1, max(x - k, 0):x + k + 1].any() for x in range(a.shape[1])] for y in range(a.shape[0])])
    beside = ~body & ~far(3)
    assert np.median(a[beside].max(-1)) < 130, "a hand has dark round it"
    away = far(max(a.shape[1] // 4, 1))
    assert not away.any() or np.median(a[away].max(-1)) > 170, "and the film keeps its light further off"
    assert body.mean() > 0.03


def test_opacity_master_and_the_blends(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    show = show_of(ctx, WALL, grey=100)
    bricks = lambda **k: item("blocks", 2, **k, **BRICKS)
    whole, half, film = show.draw(bricks()), show.draw(bricks(much=0.5), frames=1), 100
    assert np.abs(half - (0.5 * whole + 0.5 * film)).mean() < 4
    dim = show.draw(bricks(), frames=1, master=0.5)
    assert np.abs(dim - 0.5 * whole).mean() < 4, "at half master the wall is as thick as before"
    assert (show.draw(bricks(blend="add"), frames=1) >= film - 1).all() and (show.draw(bricks(blend="screen"), frames=1) >= film - 1).all() and (show.draw(bricks(blend="multiply"), frames=1) <= film + 1).all()


def test_without_a_look_in_the_grid_nothing_of_it_is_made(ctx):  # noqa: F811
    show = show_of(ctx, WALL)
    show.draw()
    assert show.out._lay is None and show.out._cell_walls == {} and show.out._neon is None


def test_a_wall_whose_clip_is_gone_is_let_go(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    show = show_of(ctx, WALL)
    show.draw(item("blocks", 7, **BRICKS))
    assert list(show.out._cell_walls) == [7]
    for _ in range(KEEP + 2):
        show.st.room.over = show.cells.frame([], 1 / 60)
    show.frame(dt=0.0, settle=False)
    assert show.out._cell_walls == {}
