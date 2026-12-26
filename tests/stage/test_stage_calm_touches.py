"""Hands that play never make the picture flash (stage.mapping.touches): what a large surface answers is slow, one answer at a time, and fits its size. Small things stay lively.

Seen on a real wall: fingers drumming on a wall sent a train of rings through all its lines with every tap, four a second, 10 swings a second over the whole picture where more than 6 is too much."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("cv2")
import flash_rig as F  # noqa: E402
from stage.mapping import things as T, touches as A  # noqa: E402
from test_stage_room_look import ctx  # noqa: E402,F401

LIMIT = 6                      # swings in any second


def answers(st):
    a = A.Answers()
    a.things = T.find(st.output().set)
    return a


def by(a, name):
    return next(t for t in a.things.all if t.name == name)


def rings(a):
    return [x for x in a.each.values() if x.code == "ripple"]


# ------------------------------------------------------------------ the rules, without a picture

def test_a_drum_roll_on_a_wall_is_one_train_of_rings_and_a_small_light_for_every_finger():
    a = answers(F.hall())
    wall = by(a, "Wall")
    most, keys = 0, []
    for k in range(240):                                                  # four seconds, eight taps a second
        if k % 8 == 0:
            keys.append(a.touched(A.Touch(wall.id, 0.2 + 0.01 * (k // 8 % 4), 0.4, "drum", 0.8, "hand 0")))
        a.frame(1 / 60)
        most = max(most, len(rings(a)))
        assert len({x.touch.x for x in a.each.values()}) >= min(1 + k // 8, 3), "every tap is seen where the finger is"
    assert most <= 2 and all(k is not None for k in keys)
    ages = sorted(x.age for x in rings(a))
    assert len(ages) < 2 or ages[1] - ages[0] >= A.REST - 1e-6


def test_two_large_surfaces_do_not_answer_at_once_and_what_touches_nothing_counts_as_large():
    a = answers(F.hall())
    for t in (A.Touch(by(a, "Wall").id, 0.2, 0.4), A.Touch(by(a, "Cloth").id, 0.7, 0.4), A.Touch(None, 0.5, 0.5)):
        a.touched(t)
    assert len(rings(a)) == 1


def test_small_things_answer_every_time_and_as_fast_as_ever():
    a = answers(F.hall())
    leaf, pot = by(a, "Leaf"), by(a, "Pot")
    for k in range(4):
        a.touched(A.Touch(leaf.id, 0.25, 0.64, "pluck"))
        a.touched(A.Touch(pot.id, 0.1, 0.85, "drum"))
    codes = [x.code for x in a.each.values()]
    assert codes.count("tremble") == 4 and codes.count("sparks") == 4
    for _ in range(9):
        a.frame(1 / 60)
    assert min(x.level for x in a.each.values()) > 0.6, "there at once"
    u = a.uniforms(F.FULL, 14.0)
    assert u["tC"][0][2] == pytest.approx(3.4), "a leaf trembles as before"


def test_rings_on_a_large_surface_pass_a_spot_slowly_begin_softly_and_are_no_stronger_than_fits_its_size():
    a = answers(F.hall())
    a.touched(A.Touch(by(a, "Wall").id, 0.2, 0.4, "knock", 1.0))
    a.frame(1 / 60)
    assert rings(a)[0].level > 0.25 and rings(a)[0].light < 0.05, "felt at once, bright only by and by"
    for _ in range(40):
        a.frame(1 / 60)
    for spacing in (6.0, 14.0, 40.0):
        u = a.uniforms((960, 600), spacing)
        assert u["tC"][0][0] / (5.6 * spacing) <= 1.11, "crests a second at one spot"
    assert u["tA"][0][3] <= 0.75 * rings(a)[0].level


@pytest.mark.parametrize("how", ["knock", "press", "pinch", "draw", "hold"])
def test_no_answer_of_a_large_surface_is_as_bright_as_that_of_a_small_one(how):
    strong = {}
    for name in ("Wall", "Pot"):
        a = answers(F.hall())
        a.touched(A.Touch(by(a, name).id, 0.1, 0.85, how), held=how in ("pinch", "draw", "hold"))
        for _ in range(60):
            a.frame(1 / 60)
        strong[name] = float(a.uniforms(F.FULL, 14.0)["tA"][0][3])
    assert 0.2 < strong["Wall"] < 0.6 * strong["Pot"]


def test_a_line_plucked_from_a_wall_glides_back_and_one_of_a_pot_swings_as_ever():
    for name, swings in (("Wall", False), ("Pot", True)):
        a = answers(F.hall())
        t = by(a, name)
        key = a.touched(A.Touch(t.id, 0.1, 0.85, "pinch"), held=True)
        a.move(key, 0.16, 0.85)
        a.frame(1 / 60)
        far = np.hypot(*a.uniforms(F.FULL, 14.0)["tC"][0][:2])
        assert bool(far <= 3.0 * 14.0 + 0.1) is not swings and far > 30
        a.release(key)
        way = []
        for _ in range(60):
            a.frame(1 / 60)
            way.append(a.uniforms(F.FULL, 14.0)["tC"][0][0])
        assert bool(min(way) < -1.0) is swings and abs(way[-1]) < 25.0, "and comes to rest"


def test_on_a_surface_with_extra_light_the_answer_is_weaker():
    strong = []
    for light in (1.0, 4.0):
        a = answers(F.hall())
        cloth = by(a, "Cloth")
        a.light = {cloth.id: light}
        a.touched(A.Touch(cloth.id, 0.7, 0.4, "knock"))
        for _ in range(40):
            a.frame(1 / 60)
        strong.append(float(a.uniforms(F.FULL, 14.0)["tA"][0][3]))
    assert strong[1] == pytest.approx(0.5 * strong[0], rel=0.01)


# ------------------------------------------------------------------ the picture

BLOCKS = dict(room_kind=2.0, room_shape=0.0, room_block=0.03)


@pytest.mark.parametrize("bpm", [120.0, 174.0])
@pytest.mark.parametrize("look", [{}, BLOCKS], ids=["neon", "blocks"])
def test_a_drum_roll_does_not_make_the_wall_flash(ctx, look, bpm):  # noqa: F811
    rig = F.Rig(ctx, F.hall(), F.SMALL, **{**F.WORST, **look}, room_play=0.0, room_hands=0.0)
    wall, m = next(t for t in rig.r.things.now.all if t.name == "Wall"), F.Meter()
    tap = 60 / bpm / 2
    due, n = 0.5, 0
    for k in range(60 * 7):
        if k / 60 >= due and n < 24:
            rig.r.touches.touched(A.Touch(wall.id, 0.24 + 0.012 * (n % 4), 0.45 - 0.01 * (n % 3), "drum", 1.0, "hand 0"))
            due, n = due + tap, n + 1
        rig.step(bpm)
        m.add(rig.picture())
    whole, third, where = F.windows(m.fine)
    fine = np.array(m.fine)
    assert (fine[60:300].max(0) - fine[60:300].min(0)).max() > 0.1, "and yet the wall answers"
    assert whole <= LIMIT and third <= LIMIT, (whole, third, where)


@pytest.mark.parametrize("bpm", [120.0, 174.0])
def test_hands_that_play_for_a_minute_with_everything_at_its_brightest_do_not_flash(ctx, bpm):  # noqa: F811
    r = F.measure(F.Rig(ctx, F.hall(), F.SMALL, **F.WORST), 60.0, bpm)
    assert sum(how in ("drum", "knock") for _, how, *_ in r["log"]) >= 5, "they did play on the large surfaces"
    assert r["whole"] <= LIMIT and r["third"] <= LIMIT, (r["whole"], r["third"], r["where"])
    assert r["strict"]["safe"], r["strict"]
