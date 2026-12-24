"""Drawing scenes of figures (stage/play/draw.py): hidden exactly by the things, on the wall by the output pass, in a cell by the compositor."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("cv2")
from stage.mapping import blocks, facing  # noqa: E402
from stage.play.room import find  # noqa: E402
from stage.play import acts, figures, testroom  # noqa: E402
from stage.play.at import At, spot  # noqa: E402
from stage.play.draw import Drawer, Show  # noqa: E402
from stage.play.engine import Drawn, Touch  # noqa: E402
from test_stage_room_look import SIZE, ctx  # noqa: E402,F401

W, H = 640, 400


@pytest.fixture(scope="module")
def room():
    return find(testroom.sset((W, H))), facing.Space(blocks.flat((W, H)))


@pytest.fixture()
def draw(ctx, room):  # noqa: F811
    held = ctx.simple_framebuffer((4, 4))                                    # as in Stage: something of the program's own is bound, and is bound again afterwards
    held.use()
    ctx.error                                                                 # what others left behind
    d = Drawer(ctx)

    def go(*figs, marks=(), size=(W, H)):
        tex = d.draw(Show(tuple(figs), tuple(marks), *room), size)
        return np.zeros((size[1], size[0], 4), int) if tex is None else np.frombuffer(tex.read(), np.uint8).reshape(size[1], size[0], 4)[::-1].astype(int)
    go.drawer = d
    yield go
    assert ctx.fbo is held
    d.release()
    assert ctx.error == "GL_NO_ERROR"


def wisp(at, look="solid", big=0.09, **k):
    return Drawn("w", "wisp", "", at._replace(**k), big, 0.12, look)


def test_a_thing_hides_a_figure_exactly_and_the_one_it_stands_before_does_not(draw, room):
    things = room[0]
    leaf = next(t for t in things.items if t.name == "Leaf 3")
    s, on = spot(things, leaf, 0.4), (things.label == leaf.n) & (things.dist < -2.6)
    out = things.dist > 2.6
    at = At(s.ex, s.ey)                                                       # half behind the leaf, half beside it
    a = draw(wisp(at))[..., 3]
    assert a[on].max() == 0 and a[out].max() > 200
    b = draw(wisp(at, before=leaf.n))[..., 3]
    assert b[on].max() > 200
    other = (things.dist < -2.6) & (things.label != leaf.n)
    assert b[other].max() == 0, "the neighbours still hide it"
    assert draw(wisp(at, front=True))[..., 3][(things.dist < -2.6)].max() > 200


def test_what_is_in_the_wall_is_not_seen_and_it_comes_out_bit_by_bit(draw):
    lit = [(draw(wisp(At(0.3, 0.35), out=o, front=True))[..., 3] > 128).sum() for o in (-1.4, -0.7, -0.4, 0.0)]
    assert lit[0] == 0 < lit[1] < lit[2] <= lit[3] * 1.05


def test_it_stands_where_it_is_said_and_looks_at_the_viewer(draw):
    a = draw(wisp(At(-0.2, 0.3), front=True))
    ys, xs = np.nonzero(a[..., 3] > 128)
    assert abs(xs.mean() - (1 - 0.2) * W / 2) < 6 and abs(ys.mean() - (H / 2 - 0.3 * W / 2)) < 12
    dark = (a[..., 3] > 200) & (a[..., :3].max(-1) < 40)                      # its eyes
    assert dark.sum() > 20 and abs(np.nonzero(dark)[1].mean() - xs.mean()) < 4
    turned = draw(wisp(At(-0.2, 0.3), front=True, yaw=0.7))
    dark = (turned[..., 3] > 200) & (turned[..., :3].max(-1) < 40)
    assert np.nonzero(dark)[1].mean() > xs.mean() + 6, "+ yaw is to the right"


@pytest.mark.parametrize("answer, where", [("own", "thing"), ("tremble", "thing"), ("glow", "thing"), ("ripple", "thing"), ("sparks", "any")])
def test_a_touched_thing_answers_and_only_it(draw, room, answer, where):
    things = room[0]
    leaf = next(t for t in things.items if t.name == "Leaf 3")
    m = Touch(leaf.id, leaf.centre[0] / W, leaf.centre[1] / H, "knock", 1.0, "w", 0.25, answer)
    a = draw(marks=[m])[..., 3]
    on = (things.label == leaf.n) & (things.dist < 0)
    assert a[on].max() > 60
    if where == "thing":
        assert a[~on].max() == 0
    assert draw(marks=[m._replace(age=2.4)])[..., 3].max() < 6, "it dies away"


def test_plain_for_lean_mode(ctx, room):  # noqa: F811
    held = ctx.simple_framebuffer((4, 4))
    held.use()
    d = Drawer(ctx, plain=True)
    tex = d.draw(Show((wisp(At(0.2, 0.3), "glow", front=True),), (), *room), (W, H))
    a = np.frombuffer(tex.read(), np.uint8).reshape(H, W, 4)[..., 3]
    assert set(np.unique(a)) <= {0, 255} and a.max() == 255                  # a figure, no soft edge, no light round it
    d.release()


def test_a_wall_s_rings_stay_off_the_things(draw, room):
    things = room[0]
    wall = things.walls[0]
    a = draw(marks=[Touch(wall.id, 0.4, 0.3, "knock", 1.0, "w", 0.4, "own")])[..., 3]
    assert a[things.dist > 2].max() > 60 and a[things.dist < -1.5].max() == 0


def test_nothing_to_see_draws_nothing(draw):
    assert draw(wisp(At(shown=0.0))).max() == 0 and draw().max() == 0


def test_every_act_in_every_look_draws(draw, room):
    things = room[0]
    s = spot(things, things.items[0], 0.5)
    for look in figures.ALL["wisp"].looks:
        for name, a in acts.of("wisp").items():
            assert draw(wisp(a.fn(0.5, At(0.2, 0.2), s, 0.09), look))[..., 3].max() >= 0
    assert draw.drawer.ctx.error == "GL_NO_ERROR"


def test_on_the_mapped_wall_with_master_and_blackout(ctx):  # noqa: F811
    from test_stage_room_look import Show as Stage, store
    st = store()
    st.output().set.apply(dict(op="replace", surfaces=testroom.surfaces(SIZE)))
    things, space = find(st.output().set), facing.Space(blocks.flat(SIZE))
    stage = Stage(ctx, st, grey=0)
    assert stage.frame().max() == 0 and stage.out._figures is None
    from stage.mapping.room_layers import Item
    good = Item("figures", dict(show=Show((Drawn("w", "wisp", "", At(0.2, 0.3, front=True), 0.2, 0.12, "solid"),), (), things, space), mapped=True), 1.0, "alpha", 1, 0)
    st.room.over = (good._replace(source=dict(show=None)), good)      # a broken one costs itself, not the next
    a = stage.frame()
    assert a.max() > 180 and stage.mode == "mapped"
    half = stage.frame(master=0.5)
    assert 0.4 < half.sum() / a.sum() < 0.6
    st.dark = True
    assert stage.frame(dark=True).max() == 0
    st.dark = False
    st.room.over = ()
    assert stage.frame().max() == 0


def test_a_cell_shows_it_in_the_picture_where_nothing_is_mapped(ctx, room):  # noqa: F811
    from stage.render.compositor import Compositor
    from test_stage_render import FakeCache
    cache = FakeCache(ctx)
    comp = Compositor(ctx, cache, size=(W, H), flash_limit=False)
    fbo = ctx.simple_framebuffer((W, H))
    show = Show((wisp(At(0.2, 0.3), front=True),), (), *room)

    def plan(mapped):
        d = dict(clip_id="gen:room_scene", name="x", position=0.0, frame=0, frames=1, opacity=1.0, reveal=None, values=dict(scale=1.0, x=0.0, y=0.0, rotate=0.0), motion=dict(kind="none", values={}, phase=0.0),
                 effects=[], gen=dict(size=1.0, light=1.0), figures=dict(show=show, mapped=mapped))
        return dict(beat=0.0, bpm=120.0, dt=1 / 60, master=1.0, layers=[dict(layer=0, uid=1, fx_layer=False, blend="alpha", opacity=1.0, values=dict(opacity=1.0), selection=None, effects=[], draws=[d])], preview=[])
    try:
        comp.render(plan(False), fbo, dt=1 / 60)
        assert np.frombuffer(fbo.read(), np.uint8).max() > 150, comp.stats()["last_error"]
        comp.render(plan(True), fbo, dt=1 / 60)
        assert np.frombuffer(fbo.read(components=3), np.uint8).max() < 3
    finally:
        comp.release()


def test_a_scene_becomes_a_loop_without_a_seam(ctx):  # noqa: F811
    import copy
    from stage.play import scene as Sc
    from stage.play.bake import frames
    s = Sc.clean(copy.deepcopy(Sc.READY["peekaboo"]))
    got = list(frames(ctx, s, (160, 100), fps=15, bpm=120, bars=4))
    assert len(got) == 4 * 4 * 0.5 * 15 and all(f.shape == (100, 160, 4) for f in got)
    lit = lambda f: f[..., :3].astype(float) * f[..., 3:] / 255
    step = [np.abs(lit(a) - lit(b)).mean() for a, b in zip(got, got[1:])]
    seam = np.abs(lit(got[-1]) - lit(got[0])).mean()
    assert max(step) > 0 and seam <= max(step) * 1.05, (seam, max(step))
    assert max(lit(f).max() for f in got) > 120
    held = ctx.simple_framebuffer((4, 4))
    held.use()
    pieces = [f for a in (0, 50, 100) for f in frames(ctx, s, (160, 100), fps=15, bpm=120, bars=4, first=a, last=a + 50)]
    assert len(pieces) == len(got) and max(np.abs(a.astype(int) - b).max() for a, b in zip(pieces, got)) <= 2
    bare = next(frames(ctx, s, (160, 100), fps=15, bpm=120, bars=4, last=1, things=False))
    assert (got[0][..., 3] > 0).mean() > 0.2 > (bare[..., 3] > 0).mean()             # the leaves it hides behind are in the picture


def test_the_ball_that_two_hands_throw_is_seen_where_it_is(draw, room):
    from stage.play import scene as Sc
    from stage.play.engine import Player
    p, seen = Player(Sc.clean(dict(figures=[dict(kind="hands")], rules=[dict(act="throw", when=dict(on="start"), beats=12)]))), 0
    for i in range(60 * 9):
        f = p.frame(i / 30, 1 / 60, {}, room[0], space=room[1])
        ball = f.troupes["hands"].ball
        if ball and ball[3] > 0.9 and i % 12 == 0 and 0.05 < ball[0] < 0.95 and 0.1 < ball[1] < 0.75:
            tex = draw.drawer.draw(Show(f.figures, f.marks, *room, f.troupes), (W, H))
            a = np.frombuffer(tex.read(), np.uint8).reshape(H, W, 4)[::-1].astype(int)
            assert a[int(ball[1] * H), int(ball[0] * W)].min() > 200, (ball, a[int(ball[1] * H), int(ball[0] * W)])      # white in the middle
            seen += 1
    assert seen >= 3
