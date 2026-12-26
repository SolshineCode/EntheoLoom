"""stage.flow: what the liquid, smoke, ripple and apart scenes do with a hit, a place and a slow computer. No GL."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import drivers as dr  # noqa: E402
from stage import effects as fx  # noqa: E402
from stage import flow as fl  # noqa: E402


def drum(fps, seconds, rate, decay=0.12, peak=1.0):
    """A drum's envelope as a driver would give it, one value a frame."""
    out = []
    for i in range(int(seconds * fps)):
        t = i / fps
        out.append(peak * math.exp(-(t % (1.0 / rate)) / decay))
    return out


def played(values, fps, **kw):
    h, pushed, count = fl.Hits(), 0.0, 0
    for v in values:
        for e in h.step(v, 1.0, (0.0, 0.0), 1.0 / fps, **kw):
            pushed += e.push
        count = h.count
    return h, pushed, count


@pytest.mark.parametrize("fps", [24, 30, 60, 144])
def test_one_hit_pushes_the_same_at_any_frame_rate(fps):
    h, pushed, n = played([1.0] + [0.0] * (2 * fps), fps)
    assert n == 1 and pushed == pytest.approx(1.0, abs=1e-6)
    assert not h.events                                   # and it is over


def test_a_hit_is_spread_over_some_frames_never_one():
    h = fl.Hits()
    first = h.step(1.0, 1.0, (0, 0), 1 / 60)[0].push
    assert 0.0 < first < 0.5


@pytest.mark.parametrize("fps", [30, 60, 144])
def test_fast_drumming_counts_every_hit(fps):
    assert played(drum(fps, 2.0, 10.0), fps)[2] == 20


def test_a_soft_attack_over_three_frames_is_one_hit():
    assert played([0.3, 0.7, 1.0, 0.9, 0.7, 0.5, 0.3, 0.1], 60)[2] == 1


@pytest.mark.parametrize("fps", [30, 60, 144])
@pytest.mark.parametrize("rise,fall", [(0.0, 0.25), (0.06, 0.25), (0.09, 0.5)])
def test_a_hit_softened_on_its_way_is_still_one_hit(fps, rise, fall):
    y, out = 0.0, []                                      # a driver with rise and fall times between the drum and the control
    for v in drum(fps, 3.0, 2.0, decay=0.18):
        tau = rise if v > y else fall
        y = v if tau == 0.0 else y + (v - y) * (1.0 - math.exp(-1.0 / fps / tau))
        out.append(y)
    h, pushed, count = played(out, fps)
    assert count == 6 and pushed > 1.4


def test_a_held_or_trembling_value_is_no_drum_roll():
    assert played([1.0] * 200, 60)[2] == 1
    assert played([0.5 + 0.02 * math.sin(i) for i in range(400)], 60)[2] == 1
    assert played([0.0] * 100, 60)[2] == 0


def test_quick_hits_are_smaller_each_so_that_they_add_up_and_do_not_flash():
    h, sizes = fl.Hits(), []
    for i, v in enumerate(drum(60, 2.0, 10.0)):
        n = h.count
        h.step(v, 1.0, (0, 0), 1 / 60)
        if h.count > n:
            sizes.append(h.events[-1].size)
    assert sizes[0] == pytest.approx(1.0) and sizes[-1] < 0.6 * sizes[0] and sizes[-1] > 0.1


def test_bad_values_do_nothing():
    h = fl.Hits()
    for v in (float("nan"), float("inf"), -3.0, None, "x"):
        h.step(v, 1.0, (0, 0), 1 / 60)
    assert h.count <= 1 and all(math.isfinite(e.size) for e in h.events)


def test_events_never_pile_up():
    h = fl.Hits()
    for i in range(400):
        assert len(h.step(1.0 if i % 2 else 0.0, 1.0, (0, 0), 0.001)) <= fl.MAX_EVENTS


def test_calm_playing_is_never_smeared_and_wild_playing_is():
    assert fl.wildness(0.0, 0.0, 0.0) == fl.wildness(0.7, 0.0, 0.05) == 0.0          # one hard hit
    assert fl.wildness(0.0, 0.5, 0.3) == 0.0                                         # a held note
    assert fl.wildness(1.4, 0.0, 0.0) > 0.4 and fl.wildness(1.5, 1.0, 1.0) == 1.0


def test_place_goes_from_low_left_to_high_right_and_stays_in_the_picture():
    a = 16 / 9
    assert fl.place(0.5, 0, 0, a) == pytest.approx((0, 0), abs=1e-6)
    lo, hi = fl.place(0.0, 0, 0, a), fl.place(1.0, 0, 0, a)
    assert lo[0] < 0 < hi[0] and lo[1] < 0 < hi[1]
    for w in (0, 0.2, 0.7, 1):
        for x in (-1, 1):
            for y in (-1, 1):
                p = fl.place(w, x, y, a)
                assert abs(p[0]) <= a and abs(p[1]) <= 1


def test_the_seconds_are_cut_into_stable_steps_and_a_stall_is_not_replayed():
    assert fl.steps(1 / 60) == (1, pytest.approx(1 / 60))
    assert fl.steps(1 / 30)[0] == 1
    n, d = fl.steps(1 / 15)
    assert n == 2 and d <= fl.MAX_DT + 1e-9
    n, d = fl.steps(3.0)
    assert n * d <= 0.1
    assert fl.steps(0.0) == (0, 0.0)


def test_fixed_steps_carry_the_rest_over():
    c = fl.FixedClock(1 / 120)
    assert [c.add(1 / 60)[0] for _ in range(5)] == [2] * 5
    total = sum(fl_n for fl_n, _ in (c.add(1 / 144) for _ in range(144)))
    assert abs(total - 120) <= 1
    assert c.add(5.0)[0] <= fl.FixedClock.MAX


def test_tiers_get_cheaper_and_the_tablet_starts_on_its_own():
    costs = [fl.reads(k, t, (1920, 1080)) for k in ("liquid",) for t in range(len(fl.TIERS))]
    assert all(a > b for a, b in zip(costs, costs[1:]))
    assert fl.first_tier(False, 1080) == 0
    lean = fl.first_tier(True, 480)
    assert fl.TIERS[lean].vel_rows == 72 and fl.TIERS[lean].name == "lean"
    assert fl.first_tier(False, 270) > 0                  # a small preview needs no big field


def test_a_second_layer_gets_a_cheaper_field():
    assert fl.tier_for(True, 480, 1) == fl.first_tier(True, 480) + 1
    assert fl.tier_for(True, 480, 99) is None             # there is a limit, and it is said


def test_slow_pictures_step_it_down_once_at_a_time_and_only_when_it_lasts():
    g = fl.Governor(target=1 / 30, tier=2, last=4)
    for _ in range(300):
        assert g.frame(1 / 30) == 2
    g.frame(0.4)                                          # one hiccup
    assert g.frame(1 / 30) == 2
    got = [g.frame(1 / 18) for _ in range(400)]
    assert got[5] == 2 and got[-1] == 4 and sorted(got) == got and 3 in got
    for _ in range(500):
        g.frame(1 / 30)
    assert g.tier == 4                                    # never up again by itself: no see-saw


def test_the_registries_offer_the_scenes_with_the_same_few_controls():
    for name in ("liquid", "smoke"):
        names = [p.name for p in fx.GENERATORS[name]["params"]]
        assert names[:len(fl.CONTROLS)] == list(fl.CONTROLS)
        assert fx.GEN_PRESETS[name]
        for pr in fx.GEN_PRESETS[name]:
            assert set(pr["values"]) <= set(names)
    for name in ("ripples", "apart"):
        names = {p.name for p in fx.EFFECTS[name]["params"]}
        assert {"hit", "strength", "where", "stream", "stir", "settle", "mix"} <= names


@pytest.mark.parametrize("owner", [("clip/0/1/2/gen", "liquid"), ("clip/0/1/2/gen", "smoke"), ("layer/1/fx/0", "ripples"),
                                   ("layer/1/fx/0", "apart")])
def test_the_ready_made_sound_drivers_are_valid(owner):
    base, name = owner
    cmds = fl.sound_drivers(base, name)
    assert cmds and any(c["path"].endswith("/hit") for c in cmds)
    reg = {**fx.GENERATORS, **fx.EFFECTS}[name]
    names = {p.name for p in reg["params"]}
    for c in cmds:
        assert c["cmd"] == "driver_add" and c["path"].startswith(base + "/") and c["path"].rsplit("/", 1)[1] in names
        assert dr.validate(c["spec"])


def test_a_show_plays_them_like_any_control_and_each_launch_is_told_apart(tmp_path):
    from stage import engine
    from stage.clock import Clock
    t = [1000.0]
    (tmp_path / "lib").mkdir()
    eng = engine.Engine(tmp_path / "lib", tmp_path / "state", clock=Clock(bpm=120.0, now=lambda: t[0]), now=lambda: t[0])

    def send(*cmds):
        for c in cmds:
            eng.submit(c)
        for _ in range(4):
            t[0] += 1 / 60
            plan = eng.frame(1 / 60)
        return [d for lay in plan["layers"] for d in lay["draws"]]
    try:
        launch = dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now")
        send(dict(cmd="slot_from_generator", deck=0, layer=0, column=0, generator="liquid"),
             dict(cmd="slot_gen_preset", deck=0, layer=0, column=0, preset="Liquid mandala"),
             *fl.sound_drivers("clip/0/0/0/gen", "liquid"),
             dict(cmd="fx_add", target="layer/0", type="ripples"), *fl.sound_drivers("layer/0/fx/0", "ripples"))
        first = send(launch)[-1]
        assert first["clip_id"] == "gen:liquid" and first["gen"]["symmetry"] == 6
        assert set(first["gen"]) == {p.name for p in fx.GENERATORS["liquid"]["params"]}
        assert send(launch)[-1]["launch"] != first["launch"]
        assert eng.live()["errors"] == []
    finally:
        eng.close()
