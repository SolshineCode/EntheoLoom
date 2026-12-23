"""stage.mapping.room: the look that flows round the mapped shapes. The drawing tests need a graphics card, are small and off screen."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage import model  # noqa: E402
from stage.mapping import nearfield as N, outputs as O, room as R, surfaces as S  # noqa: E402

SIZE = (320, 200)


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


WALL = dict(corners=box(10, 10, 310, 190))
LEAF = dict(corners=box(120, 60, 200, 140), cut=dict(rings=[box(130, 70, 190, 130)]))


def store(*surfaces):
    st = O.MappingStore(None, program_size=SIZE)
    st.attach_output(None, SIZE)
    if surfaces:
        st.command(dict(cmd="surf", op="replace", surfaces=[dict(S.new_surface(k + 1, SIZE), **s) for k, s in enumerate(surfaces)]))
    return st


# ------------------------------------------------------------------ the controls and the choice per surface

def test_it_is_off_until_asked_for_and_its_controls_are_the_shows():
    bank = {p.name: p for p in model.COMP_PARAMS}
    assert [bank[n].default for n in R.NAMES] == [c[3] for c in R.CONTROLS] and bank["room_on"].default == 0.0
    assert not R.State().on and not store(WALL).room.on
    assert not model._perf_path("comp/room_speed") and model._perf_path("comp/master"), "an edit of the look is undone like one of an effect"


def test_each_surface_chooses_and_the_default_is_not_written_down():
    st = store(WALL, LEAF)
    s = st.output().set
    st.command(dict(cmd="surf", op="set", id=2, look="both"))
    assert s.get(2)["look"] == "both" and "look" not in s.get(1)
    assert S.SurfaceSet.from_dict(json.loads(json.dumps(s.to_dict()))).get(2)["look"] == "both"
    st.command(dict(cmd="surf", op="undo"))
    assert "look" not in s.get(2)
    st.command(dict(cmd="surf", op="set", id=2, look="lines"))
    st.command(dict(cmd="surf", op="set", id=2, look="auto"))
    assert "look" not in s.get(2)
    with pytest.raises(ValueError, match="look"):
        st.command(dict(cmd="surf", op="set", id=2, look="disco"))
    a, b = s.get(1), s.get(2)
    assert (R.shown(a, "wall"), R.shown(b, "thing"), R.shown(dict(b, look="lines"), "thing"), R.shown(dict(a, look="both"), "wall"), R.shown(dict(a, look="film"), "wall")) == (1, 0, 1, 2, 0)
    assert R.shown(dict(a, content="black"), "wall") == 0, "a surface set to black stays black"


# ------------------------------------------------------------------ the clock and what guards the show

def test_freeze_stops_it_blackout_and_master_dim_it():
    s = R.State()
    s.frame(dict(room_on=1.0, room_speed=0.5), 0.1, level=0.6)
    a = s.phase
    assert abs(a - 0.05) < 1e-9 and s.level == 0.6
    s.frame({}, 0.1, frozen=True)
    assert s.phase == a and s.on, "missing values keep what was set"
    s.frame({}, 0.1, dark=True)
    assert s.level == 0.0
    s.frame(dict(room_speed=float("nan"), room_size="big"), 0.1)
    assert s.values["room_speed"] == 0.5 and s.values["room_size"] == 57.0


def test_with_the_flash_limiter_on_no_spot_changes_fast():
    s = R.State()
    v = dict(room_on=1.0, room_speed=1.0, room_fine=1.0)
    s.frame(v, 0.1, limiter=True)
    assert abs(s.phase * R.FINE / 0.1) <= R.CALM_HZ + 1e-6
    quick, calm = R.State(), R.State()
    for k in range(60):
        beat = float(k % 30 < 5)                                          # two beats a second
        quick.frame(v, 1 / 60, loud=beat)
        calm.frame(v, 1 / 60, loud=beat, limiter=True)
        if k == 4:
            assert quick.loud > 0.4 and calm.loud < 0.1


def test_the_lines_flow_from_what_there_is():
    s = R.State()
    s.values["room_from"] = 0.0
    assert R.uniforms(s, (2, 1))["rd"][2] == 0.0 and R.uniforms(s, (0, 1))["rd"][2] == 0.5, "no things: from the walls' borders"


# ------------------------------------------------------------------ the drawing

@pytest.fixture(scope="module")
def ctx():
    moderngl = pytest.importorskip("moderngl")
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as ex:                                               # noqa: BLE001
        pytest.skip(f"no graphics: {ex}")
    yield c
    c.release()


class Show:
    """The main window's output stage over a plain grey show."""

    def __init__(self, ctx, st, grey=100):
        from stage.mapping.output_pass import MappingOutput
        self.st, self.grey = st, grey
        self.out = MappingOutput(ctx, st, program_size=SIZE)
        self.fbo = ctx.simple_framebuffer(SIZE)

    def render(self, plan, target, dt=None):                              # the compositor's part
        target.use()
        target.clear(*[self.grey * plan["master"] / 255] * 3, 1.0)

    def frame(self, dt=0.0, settle=True, master=1.0, **kw):
        self.st.room.frame(kw.pop("values", {}), dt, level=master, **kw)
        m = 0.0 if kw.get("dark") else master
        for _ in range(200 if settle else 1):
            self.mode = self.out.render(self, dict(master=m), self.fbo, *SIZE, dt)
            if not settle or not self.st.room.on or (self.out._near_tex is not None and not self.out._near._busy):
                break
            import time
            time.sleep(0.005)
        self.mode = self.out.render(self, dict(master=m), self.fbo, *SIZE, 0.0)
        return np.frombuffer(self.fbo.read(components=3), np.uint8).reshape(SIZE[1], SIZE[0], 3)[::-1].astype(int)


ON = dict(room_on=1.0)


def test_off_it_costs_nothing_and_changes_nothing(ctx):
    show = Show(ctx, store(WALL, LEAF))
    a = show.frame()
    assert (a[20:180, 20:300] == 100).all() and show.out._near is None and not show.out.surf._more.keys() - {(False, True, False)}


def test_walls_get_lines_things_keep_the_film_and_the_choice_changes_it(ctx):
    st = store(WALL, LEAF)
    show = Show(ctx, st)
    a = show.frame(values=ON)
    assert show.out.gate.error == "" and (a[80:120, 140:180] == 100).all(), "the leaf keeps the show"
    wall = a[20:55, 20:300]
    assert wall.std() > 15 and wall.max() > 150 and (a[:8] == 0).all(), "bands of light on the wall, nothing beside it"
    st.command(dict(cmd="surf", op="set", id=2, look="lines"))
    st.command(dict(cmd="surf", op="set", id=1, look="film"))
    b = show.frame()
    assert (b[20:55, 20:300] == 100).all() and b[75:125, 135:185].std() > 5
    st.command(dict(cmd="surf", op="set", id=1, look="both"))
    c = show.frame()
    assert (c[20:180, 20:115] >= 99).all() and c[100, 124:129].max() > 115, "the show, with light round the outline"


def test_it_moves_stands_still_when_frozen_and_goes_dark_with_the_show(ctx):
    show = Show(ctx, store(WALL, LEAF))
    a = show.frame(values=ON)
    b = show.frame(dt=0.2)
    assert np.abs(a - b).mean() > 1.0
    assert (show.frame(dt=0.2, frozen=True) == b).all()
    half = show.frame(master=0.5)
    assert 0.35 < half[20:55, 20:300].mean() / b[20:55, 20:300].mean() < 0.65
    assert show.frame(dark=True).max() == 0, "blackout: nothing is lit"


def test_without_any_mapping_it_flows_from_the_pictures_border(ctx):
    show = Show(ctx, store())
    assert (show.frame() == 100).all() and show.mode == "direct"
    a = show.frame(values=ON)
    assert show.mode == "mapped" and a.std() > 15 and a[1:4].max() > 60


def test_curved_and_cut_surfaces_and_the_aids_over_it(ctx):
    st = store(WALL, LEAF)
    st.command(dict(cmd="surf", op="warp_shape", id=1, shape="dome", amount=0.4))
    st.command(dict(cmd="surf", op="set", id=2, look="both"))
    st.command(dict(cmd="surf", op="outline", on=True))
    show = Show(ctx, st)
    a = show.frame(values=ON)
    for _ in range(4):
        a = show.frame(dt=0.2)
    assert show.out.gate.error == "" and show.out.surf.warp_error == "" and a[30:170, 30:290].std() > 15
    assert {(True, False, True), (False, True, True)} <= set(show.out.surf._more)
    show.out.release()


def test_one_spot_changes_slowly_enough_with_the_limiter_on(ctx):
    """No pixel swings between dark and light more than three times a second, at the fastest settings and with a beat."""
    show = Show(ctx, store(WALL, LEAF))
    v = dict(room_on=1.0, room_speed=1.0, room_fine=1.0, room_music=1.0, room_size=40.0)
    seen = []
    for k in range(60):
        seen.append(show.frame(dt=1 / 30, settle=k == 0, values=v, limiter=True, loud=float(k % 15 < 3)).mean(2)[30:170:7, 30:290:7])
    x = np.array(seen)                                                    # two seconds
    lo, hi = x.min(0), x.max(0)
    up = (x > lo + 0.6 * (hi - lo)) & (hi - lo > 25)
    down = x < lo + 0.4 * (hi - lo)
    state, turns = np.zeros(lo.shape, int), np.zeros(lo.shape, int)
    for u, d in zip(up, down):
        turns += (state < 0) & u
        state = np.where(u, 1, np.where(d, -1, state))
    assert turns.max() <= 6, "at most three flashes a second"


def test_lean_mode_draws_a_simpler_one_or_none(ctx):
    from stage.lean.gate import DEGRADED, OFF, CapabilityGate
    from stage.lean.profile import PRESETS
    import dataclasses
    want = {"off": OFF, "cheap-only": DEGRADED}
    for mode, state in want.items():
        p = dataclasses.replace(next(x for x in PRESETS.values() if x.active), post_fx_mode=mode)
        assert CapabilityGate(p).features()["room_look"]["state"] == state
    st = store(WALL)
    show = Show(ctx, st)
    st.room.lean = "off"
    assert (show.frame(values=ON)[20:180, 20:300] == 100).all()
    st.room.lean = "simple"
    assert show.frame()[20:180, 20:300].std() > 15 and R.uniforms(st.room, (0, 1))["rc"][:2] == (0.0, 0.0)


def test_blackout_leaves_nothing_lit_on_any_kind_of_surface(ctx):
    """A plain colour, a lit edge and the blend's lifted black are not part of the show's picture: BLACKOUT reaches them all the same."""
    st = store(dict(WALL, content="solid", color=[1, 1, 1]), dict(LEAF, content="glow", glow=1.0))
    show = Show(ctx, st)
    assert show.frame().max() == 255
    st.dark = True
    assert show.frame(dark=True).max() == 0
    st.command(dict(cmd="surf", op="blend", edge="left", width=0.2, lift=0.2))
    assert show.frame(dark=True).max() == 0
    st.dark = False
    assert show.frame().max() == 255


# ------------------------------------------------------------------ eyes

def test_what_each_surface_shows_when_the_look_is_eyes():
    s = dict(S.new_surface(1, SIZE))
    kinds = lambda look: [R.shown(dict(s, look=look), k, kind) for k in ("wall", "thing") for kind in (0.0, 1.0)]
    assert [kinds(x) for x in ("auto", "film", "lines", "eyes", "both")] == [[1, 3, 0, 0], [0] * 4, [1] * 4, [3] * 4, [2] * 4]
    assert R.shown(dict(s, look="auto"), "wall", 2.0) == R.shown(dict(s, look="blocks"), "thing") == R.BLOCKS and R.shown(dict(s, look="auto"), "thing", 2.0) == 0


def test_the_watched_point_glides_jumps_with_the_music_or_stays_where_it_is_set():
    def path(seconds, loud=lambda t: 0.0, **v):
        st, out = R.State(), []
        st.frame(dict(v, room_on=1.0), 0.0)
        for k in range(int(seconds * 60)):
            st.frame({}, 1 / 60, loud=loud(k / 60))
            out.append(tuple(st.watch))
        return np.array(out)
    still = path(3, room_watch=1.0, room_x=0.2, room_y=0.9)
    assert np.allclose(still[-1], (0.2, 0.9), atol=1e-3) and np.allclose(still[60], (0.2, 0.9), atol=0.01)
    free = path(60)[60:]                                   # after the first glide from the middle
    assert free.min() >= 0 and free.max() <= 1 and np.ptp(free, 0).min() > 0.5 and np.abs(np.diff(free, axis=0)).max() < 0.02
    hits = path(8, loud=lambda t: 1.0 if t % 1.0 < 0.1 else 0.0, room_watch=0.5)
    ends = hits[50::60]
    assert hits.min() >= 0 and hits.max() <= 1 and (np.abs(np.diff(ends, axis=0)).max(1) > 0.02).sum() >= 4


# ------------------------------------------------------------------ looks for the inside of a thing

def _plant():
    """A stem that bends to the right, with a leaf at its end: the way through it is longer than the way through the air."""
    return [[(100, 190), (100, 60), (180, 60), (190, 40), (230, 30), (280, 45), (290, 65), (230, 90), (190, 80), (180, 68), (108, 68), (108, 190)]]


def test_the_way_goes_through_the_thing_and_a_leaf_has_a_base_and_a_tip():
    pytest.importorskip("cv2")
    from stage.mapping import ways as Y
    a = Y.build((320, 200), ((1, "wall", [box(0, 0, 320, 200)]), (2, "thing", _plant())))[::-1]
    at = lambda x, y: a[y // 2, x // 2]
    foot, bend, base, tip = at(104, 186), at(104, 70), at(200, 64), at(282, 60)
    assert foot[0] < 12 and abs(bend[0] - 118) < 14 and abs(tip[0] - 300) < 30, "up the stem, round the corner, out to the tip"
    assert foot[3] == bend[3] == 0 and base[3] == tip[3] == 1 and 0 <= base[1] < 0.25 and 0.85 < tip[1] <= 1.02 and abs(tip[2]) < 0.1
    assert at(230, 40)[2] * at(230, 82)[2] < 0 and a[:, :40].max() == 0, "the two sides differ, and beside the thing there is nothing"


def test_without_things_or_opencv_there_is_no_inside(monkeypatch):
    from stage.mapping import ways as Y
    assert Y.build((320, 200), ((1, "wall", [box(0, 0, 320, 200)]),)) is None
    monkeypatch.setitem(sys.modules, "cv2", None)
    assert Y.build((320, 200), ((2, "thing", _plant()),)) is None


THING = dict(corners=box(100, 30, 290, 190), role="object", cut=dict(rings=_plant()))


@pytest.mark.parametrize("look", ["run", "veins", "scales", "stripes", "contours", "fill", "each"])
def test_every_look_for_a_thing_lights_it_and_nothing_beside_it_and_goes_dark(ctx, look):
    pytest.importorskip("cv2")
    show = Show(ctx, store(dict(WALL, look="film"), dict(THING, look=look)))
    plain = show.frame()
    a = show.frame(values=dict(ON, room_size=30.0))
    m = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    import cv2
    cv2.fillPoly(m, [np.array(_plant()[0], np.int32)], 1)
    inner, outer = cv2.erode(m, np.ones((3, 3))) > 0, cv2.dilate(m, np.ones((5, 5))) == 0
    assert show.out.gate.error == "" and (a[outer] == plain[outer]).all()
    assert a[inner][:, 1].mean() > 12 and a[inner].std() > 6 and a[inner][:, 1].mean() > a[inner][:, 2].mean(), "it is drawn, not flat, and green rather than blue"
    show.st.dark = True
    assert show.frame(dark=True).max() == 0


def test_things_keep_the_film_until_asked(ctx):
    pytest.importorskip("cv2")
    show = Show(ctx, store(WALL, THING))
    at = lambda **v: show.frame(values=dict(ON, **v))[64, 240]
    assert (at() == 100).all() and show.out._ways_tex is None, "and nothing is worked out for it"
    assert not (at(room_things=1.0) == 100).all() and (at(room_things=0.0) == 100).all()
    wall = lambda **v: show.frame(values=dict(ON, **v))[100:180, 20:90].mean()
    full, back = wall(room_walls=0.3), wall(room_things=1.0, room_walls=0.3)
    assert abs(back / full - 0.3) < 0.02 and abs(wall(room_things=1.0, room_walls=1.0) / full - 1) < 0.01, "the walls step back beside them"
