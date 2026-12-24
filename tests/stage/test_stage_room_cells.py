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


def test_with_the_flash_limiter_no_look_can_flash():
    """Whatever moves a layer's opacity or a look's strength, and however fast it is launched again."""
    def swings(limiter, item_of):
        cells, seen = Cells(R.State()), []
        for k in range(240):
            out = cells.frame([x for x in [item_of(k)] if x is not None], 1 / 60, limiter=limiter)
            seen.append(out[0].much * out[0].source["cell"].values["room_strength"] if out else 0.0)
        return max(seen[120:]) - min(seen[120:])
    on = lambda k: k // 6 % 2 == 0
    for item_of in (lambda k: item("blocks", 1, much=1.0 if on(k) else 0.01, strength=1.0), lambda k: item("blocks", 1, strength=1.0) if on(k) else None, lambda k: item("neon", 1, strength=2.0 if on(k) else 0.0)):
        assert swings(False, item_of) > 0.9 and swings(True, item_of) < 0.25


def test_two_cells_with_hands_do_not_hurry_the_gesture():
    def steps(n):
        main, got = R.State(), []
        main.mudras.frame = lambda dt, *a: got.append(dt)
        cells = Cells(main)
        for _ in range(10):
            cells.frame([item("hands", k) for k in range(n)], 1 / 60)
        return len(got)
    assert steps(1) == steps(2) == 10 and steps(0) == 0


# ------------------------------------------------------------------ on a graphics card

W_ = SIZE[0]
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
    """How much of the film is still seen, told by two films: the light round the hands is their own."""
    cv2 = pytest.importorskip("cv2")
    show = show_of(ctx, WALL)
    a, show.grey = show.draw(item("hands", 3, hand_big=0.7, act=0.0, sweep=0.0), frames=150), 40
    b, show.grey = show.draw(item("hands", 3, hand_big=0.7, act=0.0, sweep=0.0), frames=0), 200
    film = np.abs(a.astype(float) - b).max(-1) / 160
    n = show.out._neon
    body = (np.frombuffer(n.space[0].read(), np.float32).reshape(*a.shape[:2], 4)[::-1, :, 2] > 0.5).astype("u1")
    wide = lambda k: cv2.dilate(body, np.ones((2 * k + 1, 2 * k + 1), "u1")) > 0
    beside, away = wide(4) & (body == 0), ~wide(max(a.shape[1] // 4, 1))
    assert np.median(film[beside]) < 0.5, "it steps back behind the hands"
    assert not away.any() or np.median(film[away]) > 0.85, "and keeps its light further off"
    assert body.mean() > 0.03


def test_the_light_round_the_hands_has_their_own_colour_and_they_are_brighter_than_the_rest(ctx):  # noqa: F811
    show = show_of(ctx, WALL, grey=60)
    for hue in (0.0, 0.33, 0.66):
        a = show.draw(item("hands", 3, hand_big=0.7, act=0.0, sweep=0.0, hue=hue, range=0.1, strength=1.6), frames=150 if hue == 0.0 else 3)
        n = show.out._neon
        body = np.frombuffer(n.space[0].read(), np.float32).reshape(*a.shape[:2], 4)[::-1, :, 2] > 0.5
        import cv2
        near = cv2.dilate(body.astype("u1"), np.ones((13, 13), "u1")) > 0
        ring = near & ~(cv2.dilate(body.astype("u1"), np.ones((5, 5), "u1")) > 0)
        skin, glow = a[body].mean(0), a[ring].mean(0)
        assert skin.max() > 70 and skin.max() > a[~near].mean(0).max(), (hue, skin)
        assert (skin - skin.min()) @ (glow - glow.min()) > 0.8 * np.linalg.norm(skin - skin.min()) * np.linalg.norm(glow - glow.min()), (hue, skin, glow)


def test_opacity_master_and_the_blends(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    show = show_of(ctx, WALL, grey=100)
    bricks = lambda **k: item("blocks", 2, act=0.0, **k, **BRICKS)
    whole, half, film = show.draw(bricks()), show.draw(bricks(much=0.5), frames=1), 100
    assert np.abs(half - (0.5 * whole + 0.5 * film)).mean() < 4
    dim = show.draw(bricks(), frames=1, master=0.5)
    assert np.abs(dim - 0.5 * whole).mean() < 4, "at half master the wall is as thick as before"
    assert (show.draw(bricks(blend="add"), frames=1) >= film - 1).all() and (show.draw(bricks(blend="screen"), frames=1) >= film - 1).all() and (show.draw(bricks(blend="multiply"), frames=1) <= film + 1).all()


def test_blocks_take_part_in_the_phrase_and_some_are_missing(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    show = show_of(ctx, WALL, grey=0)
    cell, light = item("blocks", 2, act=1.0, **dict(BRICKS, block=0.08)), {}
    for bar in (0.5, 6.0, 7.99):
        show.st.room.bar = bar
        light[bar] = show.draw(cell, frames=2).mean()
    assert light[6.0] > 1.4 * light[0.5] and light[6.0] > 1.4 * light[7.99], light
    show.st.room.bar, show.grey = 6.0, 200
    import cv2
    _, joint, _ = through(show, cell)
    n = int(0.08 * W_ * (1 - BRICKS["gap"]) * 0.6) | 1
    assert cv2.erode(joint.astype("u1"), np.ones((n, n), "u1")).any(), "somewhere a whole block is gone, and the film is seen"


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


def test_a_model_in_the_room_look_stays_while_a_cell_draws_with_the_same_painter():
    from stage.mapping import neon as N
    m, read = N.Models("."), []
    m._read = lambda name: read.append(name) or setattr(m, "busy", False)
    n = N.Neon.__new__(N.Neon)
    n.models, n.mesh, n.ctx = m, None, None
    import time
    for _ in range(20):
        for name in ("one", ""):
            n._solids(SIZE, dict(space=None, model=name, bodies=()))
        time.sleep(0.005)
    assert read == ["one"]


def test_a_look_answers_a_touch_with_its_own_light(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    from stage.mapping.touches import Touch
    for kind, more in (("neon", dict(act=0.0, size=30.0)), ("blocks", dict(BRICKS, depth=0.08))):
        got = {}
        for who in (None, 1):
            show = show_of(ctx, WALL)
            room = show.st.room
            show.draw(item(kind, 1, **more), frames=5)
            room.answers = who
            room.touches.touched(Touch(None, 0.5, 0.5, "drum", 1.0, "x"), "ripple")
            for _ in range(12):
                room.frame({}, 1 / 60)
            assert room.touches.count
            got[who] = show.draw(item(kind, 1, **more), frames=1)
        assert np.abs(got[1] - got[None]).max(-1).mean() > 0.3, kind


def test_a_look_that_cannot_be_drawn_is_not_tried_in_every_frame(ctx, monkeypatch):  # noqa: F811
    show, tries = show_of(ctx, WALL), []
    show.draw()

    def no(*a):
        tries.append(1)
        raise RuntimeError("no room on the card")
    monkeypatch.setattr(show.out, "_lay_look", no)
    st = show.st
    for _ in range(10):
        st.room.over = show.cells.frame([item("blocks", 1)], 1 / 60)
        assert (show.frame(dt=1 / 60, settle=False) == 200).all()
    assert len(tries) == 1
