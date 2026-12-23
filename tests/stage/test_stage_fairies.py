"""Fairies behind the mapped things. The drawing tests need a graphics card, are small and off screen."""
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
pytest.importorskip("cv2")
import fairy_scene as FS  # noqa: E402
from test_stage_engine import env, errors, run, send  # noqa: E402,F401
from test_stage_panel_static import browser, fresh, map_surfaces, tw  # noqa: E402,F401
from test_stage_automap_panel import page_of  # noqa: E402
from stage.mapping import fairies as F, fairy_draw as D, hiding as H, things as T  # noqa: E402

SIZE = (960, 540)
CIRCLE = [[300 + 60.3 * math.cos(a), 200.4 + 60.3 * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 120, endpoint=False)]


@pytest.fixture(scope="module")
def room():
    return FS.things(SIZE)


@pytest.fixture(scope="module")
def ctx():
    moderngl = pytest.importorskip("moderngl")
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as ex:                                            # noqa: BLE001
        pytest.skip(f"no graphics card: {ex}")
    yield c
    c.release()


def of(*surfaces, size=SIZE):
    from stage.mapping import outputs as O, surfaces as S
    st = O.MappingStore(None, program_size=size)
    st.attach_output(None, size)
    st.command(dict(cmd="surf", op="replace", surfaces=[dict(S.new_surface(i + 1, size), **s) for i, s in enumerate(surfaces)]))
    return st


def live(things, seconds, seed=1, fps=60, sig=None, each=None, start=None, **values):
    s = start or F.State(seed, threaded=False)
    v = {**F.DEFAULTS, "fairy_on": 1.0, "fairy_size": 60.0, **values}
    for i in range(int(seconds * fps)):
        s.frame(v, 1 / fps, things=things, output=things.output, sig=sig(i / fps) if callable(sig) else sig or {}, beat=i / fps * 2)
        if each:
            each(s, i / fps)
    return s


# ------------------------------------------------------------------ hiding

def test_the_edge_is_exact_and_nothing_is_smoothed():
    c = H.build(T.find(of(dict(role="wall", corners=FS.box(0, 0, *SIZE)), dict(role="object", corners=FS.ring_box(CIRCLE), cut=dict(rings=[CIRCLE])),
                          dict(role="object", corners=FS.box(500, 100, 700, 300))).output().set))
    y, x = np.mgrid[0:SIZE[1], 0:SIZE[0]] + 0.5
    want = np.hypot(x - 300, y - 200.4) - 60.3
    near = np.abs(want) < 5
    assert np.abs(c.dist - want)[near].max() < 0.25, "to a part of a pixel, on both sides"
    assert c.dist[100, 497] == pytest.approx(2.5, abs=0.1) and c.dist[97, 497] == pytest.approx(math.hypot(2.5, 2.5), abs=0.1), "a corner stays a corner"
    assert c.label[200, 300] != c.label[200, 600] and c.label[200, 370] == c.label[200, 300], "beside a thing: the number of the nearest"


def test_what_each_surface_is_for_them():
    wall, leaf = dict(role="wall", corners=FS.box(100, 0, 960, 540)), dict(role="object", corners=FS.box(300, 200, 400, 300))
    cloth, top = dict(role="cloth", corners=FS.box(600, 100, 800, 500)), dict(role="ceiling", corners=FS.box(100, 0, 960, 60))
    th = T.find(of(wall, leaf, cloth, top).output().set)
    c = H.build(th)
    at = lambda c, x, y: (c.dist[y, x] < 0, c.label[y, x])
    assert at(c, 50, 300) == (True, 255) and at(c, 200, 300)[0] == False and at(c, 350, 250)[0] and at(c, 700, 300)[0], "beside the wall, on it, on the leaf, on the cloth that hangs on it"  # noqa: E712
    assert at(H.build(th, {2: "front"}), 350, 250)[0] == False  # noqa: E712
    assert at(H.build(th, {2: "off"}), 350, 250) == (True, 255) and at(H.build(th, {1: "off"}), 200, 300) == (True, 255)
    alone = H.build(T.find(of(cloth).output().set))
    assert not at(alone, 700, 300)[0] and at(alone, 200, 300) == (True, 255), "a cloth alone is flown over"
    from stage.mapping import surfaces as S
    for one_ in (of(dict(corners=FS.box(0, 0, *SIZE))).output().set, S.SurfaceSet(SIZE)):
        assert (H.build(T.find(one_)).dist > 0).mean() > 0.99, "one plain surface, and none at all"
    pot, before = dict(role="object", corners=FS.box(300, 200, 500, 400)), dict(role="object", corners=FS.box(400, 250, 600, 350))
    c = H.build(T.find(of(wall, pot, before).output().set), {3: "front"})
    assert np.allclose(c.dist[300, 390:410], np.arange(390, 410) + 0.5 - 400, atol=0.05), "where one that they pass lies before one that hides them, its outline is the edge"


def test_two_walls_that_nearly_meet_are_flown_over_as_one():
    c = H.build(T.find(of(dict(role="wall", corners=FS.box(0, 0, 480, 540)), dict(role="wall", corners=FS.box(484, 0, 960, 540))).output().set))
    assert (c.dist[100:400, 470:495] > 0).all()
    c = H.build(T.find(of(dict(role="wall", corners=FS.box(0, 0, 480, 540)), dict(role="cloth", corners=FS.box(485, 0, 960, 540))).output().set))
    assert (c.dist[100:400, 470:495] > 0).all(), "a cloth beside a wall, too"


# ------------------------------------------------------------------ places

def test_a_slit_is_no_opening():
    slit = [FS.box(300, 200, 500, 300), FS.box(320, 240, 480, 248)]
    c = H.build(T.find(of(dict(role="wall", corners=FS.box(0, 0, *SIZE)), dict(role="object", corners=slit[0], cut=dict(rings=slit))).output().set))
    assert c.dist[244, 400] < 0 and c.dist[180, 400] > 0
    wide = [slit[0], FS.box(320, 215, 480, 285)]
    c = H.build(T.find(of(dict(role="wall", corners=FS.box(0, 0, *SIZE)), dict(role="object", corners=slit[0], cut=dict(rings=wide))).output().set))
    assert c.dist[250, 400] > 0, "a real opening stays one"


def test_places_to_hide_are_covered_and_open_before_them(room):
    c = H.build(room)
    got = F.spots(c)
    w, h = SIZE
    px = lambda x, y: (int(x * w / 2 + w / 2), int(h / 2 - y * w / 2))
    mine = [s for s in got if s.n != 255]
    assert len(mine) > 30 and {t.kind for t in room.items} >= {"pot"} and any(room.all[s.n - 1].name == "Pot" for s in mine)
    for s in mine:
        x, y = px(s.cx, s.cy)
        assert c.dist[y, x] < 0
        x, y = px(s.x + s.nx * 0.03, s.y + s.ny * 0.03)
        assert c.dist[y, x] > 0, "one step out of it is open wall"
    seats = F.seats(c)
    assert seats and all(abs(float(c.dist[min(max(px(s.x, s.y)[1], 0), h - 1), px(s.x, s.y)[0]])) < 4 for s in seats)


def test_without_things_they_use_the_borders():
    c = H.build(FS.things(SIZE, plant=False))
    got = F.spots(c)
    assert len(got) > 20 and all(s.n == 255 for s in got)
    out = set()
    live(FS.things(SIZE, plant=False), 25, each=lambda s, t: out.update(f.doing for f in s.life.all), fairy_shy=0.1)
    assert {"peek", "fly", "hide", "rest"} <= out


# ------------------------------------------------------------------ their life

def test_nobody_comes_or_goes_in_the_open_and_nothing_jumps(room):
    seen, last, gaps, worst = {}, {}, [], [0.0]

    def look(s, t):
        now = {id(f): (f.shown, f.pos.copy(), f.doing) for f in s.life.all}
        for k in set(seen) | set(now):
            a, b = seen.get(k, (0.0, None, "rest")), now.get(k, (0.0, None, "rest"))
            if abs(a[0] - b[0]) > 1e-3:                                # it comes or goes: then it is covered
                p = b[1] if b[1] is not None else a[1]
                d, _ = s.life.dist((p[0] - SIZE[0] / 2) / (SIZE[0] / 2), (SIZE[1] / 2 - p[1]) / (SIZE[0] / 2))
                gaps.append(d)
            if a[0] > 0.05 and b[0] > 0.05:
                worst[0] = max(worst[0], float(np.hypot(*(a[1] - b[1]))))
        seen.clear()
        seen.update(now)
        last.update({f.num: f.doing for f in s.life.all})
    live(room, 60, each=look, fairy_count=5.0, fairy_shy=0.2, fairy_front=1.0)
    assert gaps and max(gaps) < 0, "shown and hidden only behind something"
    assert worst[0] < 0.35 * 60, "px in one frame"


def test_in_front_changes_only_while_clear_of_the_thing(room):
    was, wrong, fronts = {}, [], set()

    def look(s, t):
        for f in s.life.all:
            a, b = was.get(f.num, 0), f.front
            if a != b:
                n = b or a
                m = (room.label == n) & (room.dist < 0)
                y, x = np.nonzero(m)
                S = f.size * SIZE[0] / 2
                d = np.hypot(x - f.pos[0], y - f.pos[1]).min()
                fronts.add(n)
                if d < 0.40 * S and f.shown > 0.05:
                    wrong.append((round(t, 2), f.doing, n, round(d / S, 2)))
            was[f.num] = b
    live(room, 150, each=look, fairy_count=5.0, fairy_shy=0.0, fairy_front=1.0)
    assert len(fronts) >= 2 and not wrong, wrong


def test_one_stands_on_a_fingertip_and_goes_with_it_until_the_hand_moves_away(room):
    s, v, on, far = F.State(1, threaded=False), {**F.DEFAULTS, "fairy_on": 1.0, "fairy_size": 60.0, "fairy_shy": 0.0, "fairy_count": 3.0}, 0, []
    t = [0.0]
    tips = lambda: [(640 + 20 * math.sin(t[0]), 200.0, 0.0, -1.0, 0.0 if on > 200 else 0.9, 0)]
    for i in range(60 * 60):
        t[0] = i / 60
        s.frame(v, 1 / 60, things=room, output=SIZE, tips=tips)
        for f in s.life.all:
            if f.doing == "tip":
                on += 1
                if f.t > 0.4 * f.leg[1]:
                    far.append(math.hypot(f.X - tips()[0][0], f.Y + 0.53 * f.size * SIZE[0] / 2 - 200))
    assert on > 200 and far and max(far) < 8, "px from the fingertip to its feet"
    assert on < 1200, "it leaves when the hand moves quickly"


def test_they_are_gone_softly_when_switched_off(room):
    s = live(room, 14, fairy_count=6.0, fairy_shy=0.0)
    assert len(s.life.all) == 6
    v = {**F.DEFAULTS, "fairy_on": 0.0, "fairy_size": 60.0}
    for i in range(60 * 9):
        s.frame(v, 1 / 60, things=room, output=SIZE)
        if not s.on:
            break
    assert not s.life.all and not s.on, s.words()


def test_music_calm_brings_them_out_loud_keeps_them_in_and_a_drop_moves_all(room):
    def out(level):
        n = []
        live(room, 60, seed=3, sig=dict(level=level), each=lambda s, t: n.append(sum(not f.hidden for f in s.life.all)), fairy_count=5.0, fairy_music=1.0)
        return np.mean(n)
    assert out(0.05) > 1.2 * out(0.9)
    acts = []
    kick = lambda t: dict(level=0.1 if t < 25 else 0.95, kick=1.0 if t > 25.3 and (t * 2) % 1 < 0.1 else 0.0)
    live(room, 27.5, seed=2, sig=kick, each=lambda s, t: acts.append((t, [f.doing for f in s.life.all])), fairy_count=6.0, fairy_shy=0.0, fairy_music=1.0)
    before, after = [a for t, a in acts if t < 25][-1], acts[-1][1]
    assert sum(x in ("hover", "fly", "dart", "sit") for x in before) >= 1
    assert after.count("whirl") >= 2 or sum(x in ("hide", "rest", "fly") for x in after) >= 5, (before, after)


# ------------------------------------------------------------------ one act that is asked for

def test_one_act_on_the_next_bar_while_they_are_off(room):
    s, seen = F.State(1, threaded=False), []
    v = {**F.DEFAULTS, "fairy_size": 60.0}
    s.frame(v, 1 / 60, things=room, output=SIZE, beat=1.2)
    assert not s.on
    s.ask("peek", "big leaf", when="bar")
    for i in range(60 * 10):
        s.frame(v, 1 / 60, things=room, output=SIZE, beat=1.2 + i / 30)
        seen.append((1.2 + i / 30, [f.doing for f in s.life.all]))
    first = next(b for b, a in seen if a)
    assert 4.0 <= first < 4.2 and {"peek"} <= {x for _, a in seen for x in a} <= {"peek", "rest"}
    assert not s.life.all and not s.on, "it was only that one"


def test_a_crossing_goes_from_one_thing_to_the_other(room):
    s = F.State(1, threaded=False)
    s.ask("cross", "Leaf 3", "pot")
    legs = []
    for i in range(60 * 12):
        s.frame({**F.DEFAULTS, "fairy_size": 60.0}, 1 / 60, things=room, output=SIZE)
        for f in s.life.all:
            if f.leg and (not legs or legs[-1] != (f.doing, getattr(f.leg[2], "n", None))):
                legs.append((f.doing, getattr(f.leg[2], "n", None)))
    leaf, pot = room.named("Leaf 3").n, room.named("pot").n
    assert legs[0] == ("peek", leaf) and legs[1] == ("slip_out", leaf) and ("hide", pot) in legs and legs[-1] == ("rest", pot), legs


@pytest.mark.parametrize("game", F.GAMES)
def test_two_play_with_each_other_even_when_none_was_there(room, game):
    s, near, acts = F.State(3, threaded=False), [], set()
    s.ask(game)
    for _ in range(60 * 22):
        s.frame({**F.DEFAULTS, "fairy_size": 60.0}, 1 / 60, things=room, output=SIZE)
        acts |= {f.doing for f in s.life.all}
        two = [f for f in s.life.all if f.doing == game and f.t > 1.0]
        if len(two) == 2:
            near.append(np.hypot(*(two[0].pos - two[1].pos)) / 60)
    assert ("follow" if game == "chase" else game) in acts and not s.life.all, "and both are gone again"
    assert game == "chase" or len(near) > 60 and max(near) < dict(hands=0.75, whisper=0.6)[game]


def test_what_makes_no_sense_is_refused_with_a_reason(room):
    s = live(room, 0.1)
    for bad in (dict(act="dance"), dict(act="peek", at="submarine"), dict(act="peek", when="soon"), dict(act="peek", at=True), dict(act="peek", at=["x"])):
        with pytest.raises(ValueError):
            s.ask(**bad)
    with pytest.raises(ValueError, match="Leaf 3"):
        s.ask("peek", "submarine")
    s.lean = "simple"
    with pytest.raises(ValueError, match="Lean"):
        s.ask("peek")
    assert not s.on


def test_two_wishes_at_once_and_one_just_after_switching_off(room):
    v = {**F.DEFAULTS, "fairy_on": 1.0, "fairy_size": 60.0, "fairy_shy": 0.0, "fairy_count": 5.0}
    for pair in (("hide", "peek"), ("whirl", "peek"), ("wave", "peek"), ("peek", "peek")):
        s = live(room, 14, seed=2, fairy_count=5.0, fairy_shy=0.0)
        was = {f.num: (f.X, f.Y) for f in s.life.all if f.shown > 0.05 and f.doing != "rest"}
        for w, at in zip(pair, ("Leaf 1", "pot")):
            s.ask(w, at if w == "peek" else None)
        s.frame(v, 1 / 60, things=room, output=SIZE)
        now = {f.num: (f.X, f.Y) for f in s.life.all}
        assert all(math.hypot(now[k][0] - x, now[k][1] - y) < 20 for k, (x, y) in was.items() if k in now) and set(was) <= set(now), pair
        if pair == ("peek", "peek"):
            assert sum(f.wished for f in s.life.all) == 2
    for seed in range(4):
        s = live(room, 6, seed=seed)
        off = dict(v, fairy_on=0.0)
        for _ in range(2):
            s.frame(off, 1 / 60, things=room, output=SIZE)
        s.ask("peek", "pot")
        seen = 0
        for _ in range(240):
            s.frame(off, 1 / 60, things=room, output=SIZE)
            seen += any(f.wished and f.doing == "peek" and f.shown > 0.5 for f in s.life.all)
        assert seen > 60


def test_a_wish_never_waits_for_ever(room):
    s, v = F.State(1, threaded=False), dict(F.DEFAULTS)
    s.ask("peek", when="bar")
    for _ in range(int(10 * (F.PATIENCE + 1))):
        s.frame(v, 0.1, things=room, output=SIZE, beat=5.0)            # the tempo is held
    assert not s.wishes
    s.ask("peek")
    for _ in range(int(10 * (F.PATIENCE + 1))):
        s.frame(v, 0.1, things=None, output=SIZE)                      # nothing can be worked out
    assert not s.wishes and not s.on


def test_a_freeze_holds_everything_and_a_blackout_is_still_black(room):
    s = live(room, 9, fairy_count=5.0, fairy_shy=0.0)
    a, dots = s.picture(SIZE)
    s.ask("hide")
    for _ in range(30):
        s.frame({**F.DEFAULTS, "fairy_on": 0.0, "fairy_light": 0.1, "fairy_look": 2.0}, 1 / 60, things=room, output=SIZE, level=0.2, frozen=True)
    b, after = s.picture(SIZE)
    assert s.level == 1.0 and dots.made == after.made and dots.now == after.now and np.allclose(a[:, F.D.BONE:], b[:, F.D.BONE:]) and np.allclose(a[:, 6], b[:, 6])
    s.frame({}, 1 / 60, things=room, output=SIZE, frozen=True, dark=True)
    assert s.level == 0.0


def test_the_mapping_is_pulled_about_while_they_fly():
    s, kinds = F.State(4, threaded=False), [FS.things(SIZE), FS.things(SIZE, plant=False), T.find(of(dict(role="wall", corners=FS.box(0, 0, *SIZE)), dict(role="object", corners=FS.ring_box(CIRCLE), cut=dict(rings=[CIRCLE]))).output().set)]
    v = {**F.DEFAULTS, "fairy_on": 1.0, "fairy_size": 60.0, "fairy_shy": 0.0, "fairy_count": 5.0}
    for i in range(40):
        th = kinds[i % 3]
        th = T.Things(th.items, th.walls, th.label, th.dist, th.output)      # as if somebody dragged a corner
        for _ in range(12):
            s.frame(v, 1 / 60, things=th, output=SIZE)
    big = FS.things((1920, 1080))
    was = {f.num: (f.X, f.Y) for f in s.life.all}
    s.frame(v, 1 / 60, things=big, output=(1920, 1080))
    assert all(math.hypot(f.X - 2 * was[f.num][0], f.Y - 2 * was[f.num][1]) < 40 for f in s.life.all if f.num in was and f.shown > 0.05), "another size of picture: nobody slides across it"
    s.covers.error, s.covers.ready, s.covers.want = "broken", (None, None), lambda *a: (None, None)
    s.frame(v, 1 / 60, things=big, output=(1920, 1080))
    assert not s.life.all, "with no edges known nothing is drawn"


def test_the_acts_begin_where_the_last_one_ended():
    c = H.build(FS.things(SIZE))
    s = [x for x in F.spots(c) if x.n != 255 and x.ny > 0][0]
    seat = F.seats(c)[0]
    a = F.At(s.cx, s.cy, size=0.12)
    for name, to in (("peek", s), ("slip_out", s), ("fly", (0.3, 0.2)), ("dart", (0.4, 0.2)), ("hover", None), ("whirl", (0.3, 0.1)), ("fly", seat), ("land", seat), ("sit", seat), ("sleep", seat), ("fly", s), ("hide", s), ("rest", s)):
        steps = [F.ACTS[name](u, a, to, 7) for u in np.linspace(0, 1, 200)]
        first = steps[0]
        assert math.hypot(first.x - a.x, first.y - a.y) < 0.10 * a.size, name
        assert all(math.isfinite(q.x + q.y + q.light) and 0 <= q.light <= 1.2 for q in steps)
        assert max(math.hypot(p.x - q.x, p.y - q.y) for p, q in zip(steps, steps[1:])) < 0.9 * a.size, name
        a = steps[-1]


# ------------------------------------------------------------------ the drawing

def painted(ctx, cover, figs, dots=None, size=SIZE, output=SIZE, under=0.0):
    veil = H.Veil(ctx)
    veil.load(cover)
    p = D.Painter(ctx, veil)
    t = ctx.texture(size, 4)
    f = ctx.framebuffer([t])
    f.use()
    f.clear(under, under, under, 1.0)
    try:
        p.draw(output, size, figs, dots)
        return np.frombuffer(f.read(components=3), np.uint8).reshape(size[1], size[0], 3)[::-1].astype(int)
    finally:
        for o in (p, veil, f, t):
            o.release()


def one(x, y, S, front=0.0, neon=0.0, pose="hover", light=1.0, clear=0.0):
    return dict(joints=D.pose(pose)[None], wings=np.ones(1), sway=np.zeros((1, 2)), look=np.zeros(1), t=0.3, at=np.array([[x, y]], float), J=np.array([[[S, 0], [0, -S]]], float), light=np.full(1, light), glow=np.ones(1),
                front=np.full(1, front), style=np.full(1, neon), tint=np.array([[1, 0.7, 0.4]]), halo=np.full(1, 1.2 * S), clear=np.full(1, clear), dim=np.zeros(1))


@pytest.mark.parametrize("size", [SIZE, (480, 270), (1280, 720)])
@pytest.mark.parametrize("neon", [0.0, 1.0])
def test_not_a_trace_of_light_on_the_leaf_and_a_dark_margin(ctx, size, neon):
    c = H.build(T.find(of(dict(role="wall", corners=FS.box(0, 0, *SIZE)), dict(role="object", corners=FS.ring_box(CIRCLE), cut=dict(rings=[CIRCLE]))).output().set))
    n = float(c.label[200, 300])
    dots = D.Sparks(np.array([[350 + k, 200, 3, 0, 1, 1, 1, 1, 0, 0, 0, 1] for k in range(-60, 60, 5)], np.float32), 24, 0.15)
    a = painted(ctx, c, one(352, 200, 180, neon=neon), dots, size=size).max(-1)
    k = SIZE[0] / size[0]
    y, x = np.mgrid[0:size[1], 0:size[0]] + 0.5
    d = np.hypot(x * k - 300, y * k - 200.4) - 60.3
    assert a[d < 0.6].max() == 0 if k <= 1 else a[d < -0.6 * k].max() == 0, "nothing on it, and nothing on its rim"
    assert a[(d > 3) & (d < 8)].max() > 120, "right beside the margin it is there"
    b = painted(ctx, c, one(352, 200, 180, front=n, neon=neon), None, size=size).max(-1)
    assert b[(d < -5)].max() > 120, "standing before it, it is seen on it"


def test_a_leaf_answers_to_the_light_only_while_the_fairy_stands_free(ctx):
    c = H.build(T.find(of(dict(role="wall", corners=FS.box(0, 0, *SIZE)), dict(role="object", corners=FS.ring_box(CIRCLE), cut=dict(rings=[CIRCLE]))).output().set))
    rim = c.dist < -1
    assert painted(ctx, c, one(430, 200, 100, clear=0.0)).max(-1)[rim].max() == 0
    lit = painted(ctx, c, one(430, 200, 100, clear=1.0)).max(-1)
    assert 40 < lit[rim].max() < 245 and lit[c.dist < -45].max() < 0.25 * lit[rim].max(), "its edge, and much less further in"


def test_every_pose_is_a_whole_dressed_figure(ctx):
    c = H.Cover(np.full(SIZE[::-1], 4000.0, np.float32), np.zeros(SIZE[::-1], np.uint8), SIZE, None)
    for name in D.POSES:
        a = painted(ctx, c, dict(one(480, 270, 200, pose=name), halo=np.full(1, 0.01))).max(-1) > 60
        y, x = np.nonzero(a)
        assert 4000 < a.sum() < 40000 and x.min() > 200 and x.max() < 760 and y.min() > 20 and y.max() < 520, name


def test_the_wings_blur_and_do_not_flash(ctx):
    """Light of the whole figure over a second: it breathes, it does not flash."""
    c = H.Cover(np.full(SIZE[::-1], 4000.0, np.float32), np.zeros(SIZE[::-1], np.uint8), SIZE, None)
    lum = []
    for i in range(60):
        lum.append(painted(ctx, c, dict(one(480, 270, 150), t=i / 60)).astype(float))
    whole = np.array([(x / 255) ** 2.2 for x in lum]).mean(-1)
    total = whole.sum((1, 2))
    assert np.ptp(total) < 0.20 * total.mean(), "the sum of its light stays nearly the same"


def test_no_spot_flashes_while_they_flutter_dart_and_hide(ctx, room):
    """Loud music, 125 beats a minute, eight seconds of five fairies. Every spot by itself, not only a quarter of the picture as the rule for flashes says."""
    from test_stage_forms import flashes
    cover, got, veil = H.build(room), [], H.Veil(ctx)
    veil.load(cover)
    p, t = D.Painter(ctx, veil), ctx.texture(SIZE, 4)
    f = ctx.framebuffer([t])

    def look(s, now):
        if now < 5 or round(now * 60) % 2:
            return
        f.use()
        f.clear(0, 0, 0, 1)
        figs, dots = s.picture(SIZE)
        p.draw(SIZE, SIZE, figs, dots)
        got.append(np.frombuffer(f.read(components=3), np.uint8).reshape(SIZE[1], SIZE[0], 3)[::3, ::3])
    live(room, 13, each=look, sig=lambda t: dict(level=0.8, kick=1.0 if t % 0.48 < 0.05 else 0.0), fairy_count=5.0, fairy_shy=0.0, fairy_music=1.0)
    worst = [flashes(got[k:k + 31], 30) for k in range(0, len(got) - 31, 15)]                       # second by second: how much of the picture flashes at the same time
    share = max(float((n > 3).mean()) for n in worst)
    whole = (np.array(got, float) / 255) ** 2.2 @ np.array([0.2126, 0.7152, 0.0722])
    print(f"flashes a second, worst spot: {max(n.max() for n in worst)}; most of the picture with more than three in one second: {share:.5f}; the whole picture's light changes by {np.ptp(whole.mean((1, 2))):.4f}")
    assert share < 0.01 and np.ptp(whole.mean((1, 2))) < 0.02, "the rule for flashes is a quarter of the view"
    for o in (p, veil, f, t):
        o.release()


def test_blackout_and_master_reach_them_and_errors_never_break_the_picture(ctx, room):
    from stage.mapping.output_pass import MappingOutput
    st = FS.store(SIZE)
    mo = MappingOutput(ctx, st, program_size=(320, 180))

    class Comp:
        def render(self, plan, target, dt=0.0):
            target.use()
            target.clear(0, 0, 0, 1)
    t = ctx.texture(SIZE, 4)
    f = ctx.framebuffer([t])

    def shot(**plan):
        mo.render(Comp(), dict(master=1.0, **plan), f, *SIZE, 1 / 60)
        return np.frombuffer(f.read(components=3), np.uint8).max()
    st.fairies = live(room, 9, fairy_count=5.0, fairy_shy=0.0)
    assert shot() > 150
    st.dark = True
    assert shot() == 0, "dark means dark"
    st.dark = False
    st.fairies.level = 0.0
    assert shot() == 0
    st.fairies.level = 1.0
    st.fairies.life.picture = lambda *a: 1 / 0
    assert shot() == 0 and "ZeroDivision" in mo._fairy_said
    tries = []
    del st.fairies.life.picture
    for part in mo._fairy:
        part.release()
    mo._fairy, was, D.Painter.__init__ = None, D.Painter.__init__, lambda *a: tries.append(1) or 1 / 0
    try:
        shot(), shot(), shot()
    finally:
        D.Painter.__init__ = was
    assert len(tries) == 1, "a card that refuses the programs is asked once"
    mo.release()


# ------------------------------------------------------------------ in the whole program

def settle(e, frames, seconds=20):
    """Lets the worker threads get ready between frames."""
    end = time.monotonic() + seconds
    while e.mapping.fairies.life.cover is None and time.monotonic() < end:
        run(e, 1)
        time.sleep(0.02)
    run(e, frames)


def test_the_engine_switches_them_on_and_takes_one_wish(env):  # noqa: F811
    env.mapping.attach_output(None, SIZE)
    from stage.mapping import surfaces as S
    env.mapping.command(dict(cmd="surf", op="replace", surfaces=[dict(S.new_surface(i + 1, SIZE), **s) for i, s in enumerate(FS.surfaces(SIZE))]))
    run(env, 3)
    fa = env.mapping.fairies
    assert not fa.on and env.mapping.room.things.now is None, "nothing is worked out for nobody"
    send(env, dict(cmd="fairy", act="peek", at="pot"), frames=2)
    settle(env, 5)
    assert errors(env) == [] and [f.doing for f in fa.life.all] == ["peek"] and "Pot" in fa.words()
    send(env, dict(cmd="set", path="comp/fairy_on", value=1.0), dict(cmd="set", path="comp/fairy_count", value=4.0), frames=2)
    assert len([f for f in fa.life.all if not f.guest]) == 4
    send(env, dict(cmd="fairy", act="peek", at="submarine"), frames=2)
    assert "submarine" in str(errors(env)[-1])


def test_a_new_mapping_while_they_are_out(room):
    s = live(room, 12, fairy_count=5.0, fairy_shy=0.0)
    other = FS.things(SIZE, plant=False)
    top = []
    was = {f.num: f.pos.copy() for f in s.life.all if f.shown > 0.05}
    for _ in range(600):
        s.frame({**F.DEFAULTS, "fairy_on": 1.0, "fairy_count": 5.0, "fairy_size": 60.0, "fairy_shy": 0.0}, 1 / 60, things=other, output=SIZE)
        now = {f.num: f.pos.copy() for f in s.life.all if f.shown > 0.05}
        top += [float(np.hypot(*(now[k] - was[k]))) for k in now if k in was]
        was = now
    assert max(top) < 25 and all(f.front == 0 for f in s.life.all if f.hidden)


def test_the_viewer_sees_them_upright_and_equally_large():
    from stage.mapping import blocks as B, facing
    g = B.flat(SIZE)
    plain = F.Upright(facing.Space(g), SIZE)
    assert np.allclose(plain.at(480, 270), [1, 0, 0, -1], atol=0.02) and np.allclose(plain.at(100, 100), [1, 0, 0, -1], atol=0.35)
    s = facing.Space(g, B.viewer(g, 1.0, 0.8, 0.0, 0.0))
    j = np.array(F.Upright(s, SIZE).at(480, 270)).reshape(2, 2)
    assert np.linalg.det(j) == pytest.approx(-1, abs=0.15) and j[0, 0] > 1.05 * abs(j[1, 1]), "from the side the wall is foreshortened: it is drawn wider there"


# ------------------------------------------------------------------ the rest of the program knows them

def test_panel_midi_assistant_and_surfaces_know_them():
    from stage import assistant as A, midi, model
    panel = ROOT / "stage" / "panel"
    words, state = (panel / "mapping_fairies.js").read_text("utf-8"), (panel / "state.js").read_text("utf-8")
    for name, lo, hi, default, label, meaning in F.CONTROLS:
        assert f"['{name}', {lo:g}, {hi:g}, {default:g}]" in state and re.search(rf"{name}: \['{re.escape(label)}'", words), name
        assert midi.target_label(f"comp/{name}") == (label if name == "fairy_on" else f"Fairies: {label.lower()}")
        A.check_command(dict(cmd="set", path=f"comp/{name}", value=default))
        assert any(p.name == name for p in model.COMP_PARAMS)
    assert set(re.findall(r"(\w+): '", words.split("FAIRY_WORDS = {")[1].split("}")[0])) == set(H.CHOICES)
    A.check_command(dict(cmd="fairy", act="peek", at="big leaf", when="bar"))
    assert "fairy_on" in A.build_manual()
    st = FS.store(SIZE)
    st.command(dict(cmd="surf", op="set", id=3, fairy="off"))
    assert next(s for s in st.output().set.surfaces if s["id"] == 3)["fairy"] == "off"
    with pytest.raises(ValueError):
        st.command(dict(cmd="surf", op="set", id=3, fairy="eat"))


def test_switched_off_they_cost_nothing(room):
    s = F.State()
    asked = []
    for _ in range(5):
        s.frame(dict(F.DEFAULTS), 1 / 60, things=lambda: asked.append(1), output=SIZE)
    assert not asked and not s.on and s.picture(SIZE) is None


def test_the_processor_has_little_to_do(room):
    s = live(room, 6, fairy_count=7.0, fairy_shy=0.0)
    v, t = {**F.DEFAULTS, "fairy_on": 1.0, "fairy_count": 7.0, "fairy_size": 60.0, "fairy_shy": 0.0}, []
    for _ in range(200):
        a = time.perf_counter()
        s.frame(v, 1 / 60, things=room, output=SIZE)
        s.picture(SIZE)
        t.append(time.perf_counter() - a)
    a, k = np.ones((7, 3, 3), np.float32), time.perf_counter()
    for _ in range(3000):
        a @ a
    k = (time.perf_counter() - k) / 3000 / 2.5e-6                      # how many times slower this machine is now than when it has nothing else to do
    print(f"ms: {np.percentile(t, 50) * 1000:.2f}, the machine is {k:.1f} times as slow as alone")
    assert np.percentile(t, 20) < 0.0010 * max(k, 1.0)


def test_a_loop_with_transparency_closes(ctx):
    sys.path.insert(0, str(ROOT / "tools"))
    import bake_fairies as B
    got = list(B.frames(ctx, (320, 180), 10.0, 15, 3, 45.0, 0.0))
    assert len(got) == 150 and got[0].max() == 0 and got[-1].max() == 0
    a = np.array([f[..., 3].max() for f in got])
    assert a.max() > 200 and (a > 60).mean() > 0.15, "somebody is there for a good part of it"
    lit = B.straight(np.uint8([[[100, 50, 0, 0], [0, 0, 0, 0], [60, 60, 60, 120]]]))[0]
    assert lit.tolist() == [[255, 128, 0, 100], [0, 0, 0, 0], [128, 128, 128, 120]]
    with pytest.raises(ValueError):
        next(B.frames(ctx, (320, 180), 3.0))


def test_the_card_in_the_panel(browser, fresh):  # noqa: F811
    mock, page, bad = page_of(browser, fresh)
    page.get_by_role("button", name="+ Quad").click()
    base = lambda n: mock.comp.bank.base(n)
    card = page.get_by_role("region", name="Fairies", exact=True)
    sw = card.get_by_role("button", name="Fairies behind the mapped things")
    assert sw.get_attribute("aria-pressed") == "false"
    sw.click()
    assert tw(lambda: base("fairy_on") == 1) and tw(lambda: sw.get_attribute("aria-pressed") == "true")
    card.get_by_label("Fairies: how many", exact=True).evaluate("(e) => { e.value = 5; e.dispatchEvent(new Event('input', { bubbles: true })); }")
    assert tw(lambda: abs(base("fairy_count") - 5) < 0.1)
    page.get_by_label("This surface for the fairies").select_option("off")
    assert tw(lambda: map_surfaces(mock)[0].get("fairy") == "off")
    n = len(mock.log)
    card.get_by_role("button", name="Fairies: peek").click()
    assert tw(lambda: [c for c in mock.log[n:] if c["cmd"] == "fairy"] and mock.log[-1]["act"] == "peek")
    import os
    if os.environ.get("ROOM_SHOTS"):
        card.locator("summary").first.click()
        card.evaluate("e => e.scrollIntoView({block: 'start'})")
        page.screenshot(path=str(Path(os.environ["ROOM_SHOTS"]) / "fairies_card.png"))
    assert not bad, bad
