"""stage.params + stage.drivers: every control is a parameter, and every parameter can be driven. Pure Python."""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from stage import drivers as dr  # noqa: E402
from stage import params as pm  # noqa: E402

OPACITY = pm.Param("opacity", 0.0, 1.0, 1.0)
SCALE = pm.Param("scale", 0.1, 4.0, 1.0)
HUE = pm.Param("hue", 0.0, 1.0, 0.0, wrap=True)
FOLDS = pm.Param("folds", 2, 24, 6, kind="int")
ON = pm.Param("on", 0, 1, 0, kind="bool")


def sig(**kw):
    base = dict(level=0.0, low=0.0, mid=0.0, high=0.0, kick=0.0, snare=0.0, hat=0.0, onset=0.0, flux=0.0,
                beat=0.0, beat_phase=0.0, bar_phase=0.0, phrase_phase=0.0, bpm=120.0, clip_pos=0.0)
    base.update(kw)
    return base


def run(spec, signals, dt=1 / 60, n=1):
    rt = dr.DriverRuntime(dr.validate(spec))
    x = 0.0
    for _ in range(n):
        x = rt.step(dt, signals)
    return x


# ---------------------------------------------------------------- params

def test_param_clean_clamps_rounds_and_wraps():
    assert OPACITY.clean(1.7) == 1.0 and OPACITY.clean(-3) == 0.0
    assert FOLDS.clean(6.6) == 7 and isinstance(FOLDS.clean(6.6), int)
    assert ON.clean(0.4) == 0 and ON.clean(0.6) == 1
    assert HUE.clean(1.25) == pytest.approx(0.25) and HUE.clean(-0.25) == pytest.approx(0.75)
    for bad in (float("nan"), float("inf"), "x", None):
        assert OPACITY.clean(bad) == OPACITY.default


@pytest.mark.parametrize("args", [("a", 1.0, 1.0, 1.0), ("a", 2.0, 1.0, 1.5), ("a", 0.0, 1.0, 2.0), ("", 0.0, 1.0, 0.5)])
def test_param_rejects_a_bad_definition(args):
    with pytest.raises(ValueError):
        pm.Param(*args)


def test_evaluate_with_no_drivers_is_the_base_value():
    assert pm.evaluate(OPACITY, 0.4, []) == pytest.approx(0.4)
    assert pm.evaluate(OPACITY, 9.0, []) == 1.0


def test_add_mode_moves_by_a_share_of_the_range():
    spec = dr.validate(dict(kind="audio", source="low", mode="add", amount=0.5))
    assert pm.evaluate(SCALE, 1.0, [(spec, 1.0)]) == pytest.approx(1.0 + 0.5 * 3.9)
    assert pm.evaluate(SCALE, 1.0, [(spec, 0.0)]) == pytest.approx(1.0)
    neg = dr.validate(dict(kind="audio", source="low", mode="add", amount=-1.0))
    assert pm.evaluate(OPACITY, 0.3, [(neg, 1.0)]) == 0.0                      # clamped at the bottom


def test_scale_mode_lets_sound_open_the_control():
    spec = dr.validate(dict(kind="audio", source="low", mode="scale", depth=1.0))
    assert pm.evaluate(OPACITY, 0.8, [(spec, 0.0)]) == pytest.approx(0.0)       # silent: fully closed
    assert pm.evaluate(OPACITY, 0.8, [(spec, 1.0)]) == pytest.approx(0.8)       # loud: the base value
    half = dr.validate(dict(kind="audio", source="low", mode="scale", depth=0.5))
    assert pm.evaluate(OPACITY, 0.8, [(half, 0.0)]) == pytest.approx(0.4)


def test_range_mode_owns_the_control_between_two_points():
    spec = dr.validate(dict(kind="audio", source="low", mode="range", lo=0.25, hi=0.75))
    assert pm.evaluate(SCALE, 3.3, [(spec, 0.0)]) == pytest.approx(0.1 + 0.25 * 3.9)   # base is ignored
    assert pm.evaluate(SCALE, 3.3, [(spec, 1.0)]) == pytest.approx(0.1 + 0.75 * 3.9)
    rev = dr.validate(dict(kind="audio", source="low", mode="range", lo=1.0, hi=0.0))
    assert pm.evaluate(OPACITY, 0.5, [(rev, 1.0)]) == pytest.approx(0.0)        # a reversed range inverts


def test_modes_combine_in_a_fixed_order_range_then_scale_then_add():
    r = dr.validate(dict(kind="audio", source="low", mode="range", lo=0.0, hi=1.0))
    s = dr.validate(dict(kind="audio", source="mid", mode="scale", depth=1.0))
    a = dr.validate(dict(kind="audio", source="high", mode="add", amount=0.1))
    for order in ([(r, 0.8), (s, 0.5), (a, 1.0)], [(a, 1.0), (s, 0.5), (r, 0.8)]):
        assert pm.evaluate(OPACITY, 0.2, order) == pytest.approx(0.8 * 0.5 + 0.1)


def test_wrapped_and_integer_params_evaluate_sensibly():
    a = dr.validate(dict(kind="lfo", mode="add", amount=1.0))
    assert pm.evaluate(HUE, 0.5, [(a, 0.75)]) == pytest.approx(0.25)
    assert pm.evaluate(FOLDS, 6, [(a, 0.5)]) == 17 and isinstance(pm.evaluate(FOLDS, 6, [(a, 0.5)]), int)


def test_a_disabled_driver_contributes_nothing():
    off = dr.validate(dict(kind="audio", source="low", mode="add", amount=1.0, enabled=False))
    assert pm.evaluate(OPACITY, 0.3, [(off, 1.0)]) == pytest.approx(0.3)


# ---------------------------------------------------------------- driver validation

@pytest.mark.parametrize("bad", [
    None, "audio", {}, dict(kind="nope"), dict(kind="audio", source="bogus"), dict(kind="audio", source="low", mode="x"),
    dict(kind="step", steps=[]), dict(kind="step", steps=["a"]), dict(kind="step", steps=[0.5] * 65),
    dict(kind="clip", points=[[0, 0]]), dict(kind="clip", points="x"), dict(kind="macro", index=99),
    dict(kind="lfo", shape="wobble"), dict(kind="trigger", source="low"), dict(kind="audio", source="low", curve="bent"),
])
def test_validate_rejects_bad_specs(bad):
    with pytest.raises(ValueError):
        dr.validate(bad)


def test_validate_clamps_numbers_drops_unknown_keys_and_is_idempotent():
    c = dr.validate(dict(kind="audio", source="low", gain=99, floor=-2, attack_ms="x", release_ms=1e9, amount=7,
                         junk=1, mode="add"))
    assert c["gain"] == dr.GAIN_MAX and c["floor"] == 0.0 and c["amount"] == 1.0 and "junk" not in c
    assert c["release_ms"] == dr.RELEASE_MAX_MS and c["attack_ms"] == 0.0
    assert dr.validate(c) == c
    json.dumps(c)
    for kind in dr.KINDS:
        d = dr.validate(dr.default_spec(kind))
        assert dr.validate(d) == d and d["kind"] == kind
        json.dumps(d)


def test_non_finite_numbers_never_survive_validation():
    c = dr.validate(dict(kind="lfo", rate_beats=float("nan"), phase=float("inf"), amount=float("-inf")))
    assert all(math.isfinite(v) for v in c.values() if isinstance(v, float))


# ---------------------------------------------------------------- audio follower

def test_audio_driver_follows_its_band_with_gain_and_floor():
    assert run(dict(kind="audio", source="low", release_ms=0), sig(low=0.5)) == pytest.approx(0.5)
    assert run(dict(kind="audio", source="low", gain=2.0, release_ms=0), sig(low=0.3)) == pytest.approx(0.6)
    assert run(dict(kind="audio", source="low", gain=4.0, release_ms=0), sig(low=0.9)) == 1.0
    assert run(dict(kind="audio", source="low", floor=0.5, release_ms=0), sig(low=0.4)) == 0.0
    assert run(dict(kind="audio", source="low", floor=0.5, release_ms=0), sig(low=0.75)) == pytest.approx(0.5)
    assert run(dict(kind="audio", source="mid", release_ms=0), sig(low=1.0, mid=0.2)) == pytest.approx(0.2)


def test_audio_release_is_the_fall_time():
    rt = dr.DriverRuntime(dr.validate(dict(kind="audio", source="low", release_ms=300)))
    assert rt.step(1 / 60, sig(low=1.0)) == pytest.approx(1.0)                   # no attack time: straight up
    xs = [rt.step(1 / 60, sig(low=0.0)) for _ in range(60)]
    assert xs[0] < 1.0 and all(b <= a for a, b in zip(xs, xs[1:]))               # falls, never rises
    assert 0.2 < xs[8] < 0.75                                                    # still falling after 150 ms
    assert xs[-1] < 0.05                                                         # gone after a second
    slow = dr.DriverRuntime(dr.validate(dict(kind="audio", source="low", release_ms=2000)))
    slow.step(1 / 60, sig(low=1.0))
    assert [slow.step(1 / 60, sig(low=0.0)) for _ in range(60)][-1] > xs[-1] + 0.3


def test_audio_attack_slows_the_rise_and_is_frame_rate_independent():
    spec = dict(kind="audio", source="low", attack_ms=200, release_ms=200)
    a = run(spec, sig(low=1.0), dt=1 / 60, n=12)                                 # 200 ms in 12 steps
    b = run(spec, sig(low=1.0), dt=1 / 30, n=6)                                  # 200 ms in 6 steps
    assert 0.5 < a < 0.75 and a == pytest.approx(b, abs=0.01)


def test_missing_or_broken_signals_read_as_zero():
    for s in ({}, dict(low=float("nan")), dict(low="x"), dict(low=None), None):
        assert run(dict(kind="audio", source="low", release_ms=0), s) == 0.0
    assert run(dict(kind="audio", source="low", release_ms=0), sig(low=7.0)) == 1.0


# ---------------------------------------------------------------- triggers

def test_trigger_fires_on_the_onset_and_decays_in_beats():
    rt = dr.DriverRuntime(dr.validate(dict(kind="trigger", source="kick", decay_beats=1.0)))
    assert rt.step(1 / 60, sig(kick=0.0)) == 0.0
    assert rt.step(1 / 60, sig(kick=1.0)) == pytest.approx(1.0)
    xs = [rt.step(1 / 60, sig(kick=0.0)) for _ in range(30)]                     # one beat at 120 BPM is 30 frames
    assert all(b < a for a, b in zip(xs, xs[1:])) and xs[-1] < 0.08
    fast = dr.DriverRuntime(dr.validate(dict(kind="trigger", source="kick", decay_beats=1.0)))
    fast.step(1 / 60, sig(kick=1.0, bpm=240.0))
    assert [fast.step(1 / 60, sig(bpm=240.0)) for _ in range(15)][-1] == pytest.approx(xs[-1], abs=0.02)


def test_trigger_needs_a_new_onset_to_fire_again_and_can_follow_the_beat():
    rt = dr.DriverRuntime(dr.validate(dict(kind="trigger", source="kick", decay_ms=100)))
    rt.step(1 / 60, sig(kick=1.0))
    held = [rt.step(1 / 60, sig(kick=1.0)) for _ in range(20)]                   # a stuck-high signal is one hit
    assert held[-1] < 0.05
    rt.step(1 / 60, sig(kick=0.0))
    assert rt.step(1 / 60, sig(kick=1.0)) == pytest.approx(1.0)
    onbeat = dr.DriverRuntime(dr.validate(dict(kind="trigger", source="beat", decay_ms=50)))
    assert onbeat.step(1 / 60, sig(beat=0.9)) == 0.0
    assert onbeat.step(1 / 60, sig(beat=1.02)) == pytest.approx(1.0)             # crossed a whole beat
    bar = dr.DriverRuntime(dr.validate(dict(kind="trigger", source="bar", decay_ms=50)))
    bar.step(1 / 60, sig(beat=2.9))
    assert bar.step(1 / 60, sig(beat=3.1)) == 0.0
    assert bar.step(1 / 60, sig(beat=4.05)) == pytest.approx(1.0)


def test_trigger_survives_the_beat_jumping_backwards():
    rt = dr.DriverRuntime(dr.validate(dict(kind="trigger", source="beat", decay_ms=50)))
    rt.step(1 / 60, sig(beat=33.5))
    assert rt.step(1 / 60, sig(beat=0.01)) in (0.0, pytest.approx(1.0))          # a resync: no crash, no NaN
    assert rt.step(1 / 60, sig(beat=1.0)) == pytest.approx(1.0)


# ---------------------------------------------------------------- lfo, steps, clip envelope, macro

@pytest.mark.parametrize("shape,beat,want", [
    ("sine", 0.0, 0.5), ("sine", 1.0, 1.0), ("sine", 3.0, 0.0), ("triangle", 0.0, 0.0), ("triangle", 2.0, 1.0),
    ("triangle", 1.0, 0.5), ("saw", 1.0, 0.25), ("saw", 3.0, 0.75), ("ramp", 1.0, 0.75), ("square", 1.0, 1.0),
    ("square", 3.0, 0.0),
])
def test_lfo_shapes_over_a_four_beat_cycle(shape, beat, want):
    assert run(dict(kind="lfo", shape=shape, rate_beats=4.0), sig(beat=beat)) == pytest.approx(want, abs=1e-6)


def test_lfo_phase_rate_and_free_running():
    assert run(dict(kind="lfo", shape="saw", rate_beats=4.0, phase=0.5), sig(beat=1.0)) == pytest.approx(0.75)
    assert run(dict(kind="lfo", shape="saw", rate_beats=1.0), sig(beat=7.25)) == pytest.approx(0.25)
    free = dict(kind="lfo", shape="saw", sync="free", rate_hz=1.0)
    assert run(free, sig(beat=123.0), dt=0.01, n=25) == pytest.approx(0.25, abs=1e-6)   # ignores the beat


def test_random_lfo_holds_for_a_cycle_and_is_repeatable():
    spec = dict(kind="lfo", shape="random", rate_beats=1.0)
    a, b, c = run(spec, sig(beat=3.1)), run(spec, sig(beat=3.9)), run(spec, sig(beat=4.1))
    assert a == b and a != c and 0.0 <= a <= 1.0 and 0.0 <= c <= 1.0
    assert run(spec, sig(beat=3.1)) == a                                         # same beat, same value
    smooth = [run(dict(kind="lfo", shape="noise", rate_beats=1.0), sig(beat=3.0 + i / 20)) for i in range(40)]
    assert max(abs(y - x) for x, y in zip(smooth, smooth[1:])) < 0.2             # no jumps
    assert max(smooth) - min(smooth) > 0.05                                      # but it moves


def test_step_sequencer_walks_its_steps_and_can_glide():
    spec = dict(kind="step", steps=[0.0, 1.0, 0.5, 0.25], rate_beats=1.0)
    assert [run(spec, sig(beat=b)) for b in (0.2, 1.2, 2.2, 3.2, 4.2)] == pytest.approx([0.0, 1.0, 0.5, 0.25, 0.0])
    glide = dict(kind="step", steps=[0.0, 1.0], rate_beats=1.0, glide=1.0)
    assert run(glide, sig(beat=0.5)) == pytest.approx(0.5)


def test_clip_envelope_follows_the_position_in_the_clip():
    spec = dict(kind="clip", points=[[0.0, 0.0], [0.5, 1.0], [1.0, 0.2]])
    assert [run(spec, sig(clip_pos=p)) for p in (0.0, 0.25, 0.5, 0.75, 1.0)] == pytest.approx([0.0, 0.5, 1.0, 0.6, 0.2])
    assert run(dict(kind="clip", points=[[0.6, 1.0], [0.2, 0.0]]), sig(clip_pos=0.4)) == pytest.approx(0.5)  # sorted


def test_macro_reads_its_dial():
    assert run(dict(kind="macro", index=3), dict(macro3=0.7)) == pytest.approx(0.7)
    assert run(dict(kind="macro", index=3), {}) == 0.0


def test_curve_and_invert_shape_the_output():
    lin = run(dict(kind="macro", index=0), dict(macro0=0.5))
    exp = run(dict(kind="macro", index=0, curve="exp"), dict(macro0=0.5))
    log = run(dict(kind="macro", index=0, curve="log"), dict(macro0=0.5))
    assert exp < lin < log
    assert run(dict(kind="macro", index=0, curve="scurve"), dict(macro0=0.5)) == pytest.approx(0.5)
    assert run(dict(kind="macro", index=0, invert=True), dict(macro0=0.2)) == pytest.approx(0.8)
    for curve in dr.CURVES:
        assert run(dict(kind="macro", index=0, curve=curve), dict(macro0=0.0)) == pytest.approx(0.0)
        assert run(dict(kind="macro", index=0, curve=curve), dict(macro0=1.0)) == pytest.approx(1.0)


def test_every_kind_stays_in_range_for_any_dt_and_garbage_signals():
    junk = [None, {}, dict(beat=float("nan"), bpm=0.0), dict(beat=-5.0, bpm=-10.0, clip_pos=9.0, low=1e9)]
    for kind in dr.KINDS:
        rt = dr.DriverRuntime(dr.validate(dr.default_spec(kind)))
        for dt in (0.0, 1e-6, 1 / 60, 5.0, -1.0, float("nan")):
            for s in junk:
                x = rt.step(dt, s)
                assert isinstance(x, float) and 0.0 <= x <= 1.0, (kind, dt, s, x)


# ---------------------------------------------------------------- the bank: a group of driven controls

def bank():
    return pm.ParamBank(dict(opacity=OPACITY, scale=SCALE, folds=FOLDS))


def test_bank_evaluates_base_values_and_drivers_each_frame():
    b = bank()
    assert b.values(1 / 60, sig()) == dict(opacity=1.0, scale=1.0, folds=6)
    b.set_base("opacity", 0.5)
    i = b.add_driver("scale", dict(kind="audio", source="low", mode="add", amount=0.5, release_ms=0))
    assert i == 0
    v = b.values(1 / 60, sig(low=1.0))
    assert v["opacity"] == 0.5 and v["scale"] == pytest.approx(1.0 + 0.5 * 3.9)
    assert b.values(1 / 60, sig(low=0.0))["scale"] == pytest.approx(1.0)


def test_bank_edit_remove_and_limit():
    b = bank()
    for _ in range(pm.MAX_DRIVERS):
        b.add_driver("opacity", dict(kind="macro", index=0))
    with pytest.raises(ValueError):
        b.add_driver("opacity", dict(kind="macro", index=0))
    b.update_driver("opacity", 0, dict(kind="macro", index=2, mode="range", lo=0.0, hi=1.0))
    assert b.values(1 / 60, dict(macro2=0.3))["opacity"] == pytest.approx(0.3, abs=1e-6)
    b.remove_driver("opacity", 0)
    assert len(b.drivers("opacity")) == pm.MAX_DRIVERS - 1
    for bad in (lambda: b.set_base("nope", 1), lambda: b.add_driver("nope", {}), lambda: b.remove_driver("opacity", 99),
                lambda: b.add_driver("opacity", dict(kind="bogus"))):
        with pytest.raises((ValueError, KeyError, IndexError)):
            bad()


def test_editing_a_driver_keeps_its_runtime_so_the_picture_does_not_jump():
    b = bank()
    b.add_driver("opacity", dict(kind="audio", source="low", mode="range", lo=0.0, hi=1.0, release_ms=2000))
    b.values(1 / 60, sig(low=1.0))
    b.update_driver("opacity", 0, dict(kind="audio", source="low", mode="range", lo=0.0, hi=1.0, release_ms=1900))
    assert b.values(1 / 60, sig(low=0.0))["opacity"] > 0.9          # the follower kept its level through the edit


def test_bank_round_trips_through_json_and_ignores_unknown_params():
    b = bank()
    b.set_base("scale", 2.0)
    b.add_driver("scale", dict(kind="lfo", shape="sine", rate_beats=8.0, mode="add", amount=0.2))
    data = json.loads(json.dumps(b.to_json()))
    data["gone_param"] = dict(base=1.0, drivers=[])
    data["folds"] = dict(base="broken", drivers=[dict(kind="bogus")])
    c = bank()
    c.load_json(data)
    assert c.to_json()["scale"] == b.to_json()["scale"]
    assert c.values(1 / 60, sig())["folds"] == 6                    # a broken entry falls back to the default
    assert c.values(1 / 60, sig(beat=2.0)) == b.values(1 / 60, sig(beat=2.0))


def test_bank_reports_what_each_driver_is_doing_for_the_meters():
    b = bank()
    b.add_driver("opacity", dict(kind="audio", source="low", mode="scale", depth=1.0, release_ms=0))
    b.values(1 / 60, sig(low=0.6))
    assert b.meters()["opacity"] == [pytest.approx(0.6)]


# ---------------------------------------------------------------- review fixes

HUGE = 10 ** 400


def test_finite_helper_is_overflow_safe():
    from stage._strict import finite
    assert finite(1) == 1.0 and finite(2.5) == 2.5 and finite(10 ** 300) == 1e300
    for bad in (HUGE, -HUGE, float("nan"), float("inf"), True, False, "1", None, [1]):
        assert finite(bad) is None


def test_huge_json_integers_never_raise():
    assert OPACITY.clean(HUGE) == OPACITY.default
    with pytest.raises(ValueError):
        pm.Param("a", 0, HUGE, 1)
    assert pm.evaluate(OPACITY, HUGE, []) == OPACITY.default
    spec = dr.validate(dict(kind="audio", source="low", gain=HUGE, floor=HUGE, amount=HUGE, release_ms=HUGE))
    assert spec["gain"] == 1.0 and spec["amount"] == 0.5
    with pytest.raises(ValueError):
        dr.validate(dict(kind="step", steps=[0.5, HUGE]))
    assert dr.validate(dict(kind="clip", points=[[0.0, 0.0], [HUGE, HUGE]]))["points"]
    rt = dr.DriverRuntime(dr.validate(dict(kind="lfo")))
    assert 0.0 <= rt.step(HUGE, dict(beat=HUGE, bpm=HUGE, low=HUGE)) <= 1.0
    assert 0.0 <= dr.DriverRuntime(dr.validate(dict(kind="audio", source="low"))).step(1 / 60, dict(low=HUGE)) <= 1.0


def test_load_json_never_raises_on_huge_integers():
    text = ('{"opacity": {"base": 1' + "0" * 400 + ', "drivers": [{"kind": "audio", "source": "low", "gain": 1' + "0" * 400 +
            '}, {"kind": "step", "steps": [0.5, 1' + "0" * 400 + ']}, {"kind": "clip", "points": [[0, 1' + "0" * 400 +
            '], [1, 0]]}]}, "scale": {"base": 1' + "0" * 400 + '}}')
    b = bank()
    b.load_json(json.loads(text))
    assert b.base("opacity") == 1.0 and b.base("scale") == 1.0
    assert len(b.drivers("opacity")) == 2          # the step with a huge number is dropped, the others survive
    b.values(1 / 60, sig())


def test_clip_envelope_vertical_step_keeps_its_order_and_reads_the_later_value_at_x():
    spec = dr.validate(dict(kind="clip", points=[[0, .8], [.5, .8], [.5, .2], [1, .2]]))
    assert spec["points"] == [[0.0, .8], [.5, .8], [.5, .2], [1.0, .2]]
    ys = [run(spec, sig(clip_pos=p)) for p in (0.0, 0.25, 0.4999, 0.5, 0.75, 1.0)]
    assert ys == pytest.approx([.8, .8, .8, .2, .2, .2])


def test_retune_to_a_new_source_resets_the_trigger():
    rt = dr.DriverRuntime(dr.validate(dict(kind="trigger", source="kick", decay_ms=1000)))
    rt.step(1 / 60, sig(kick=1.0))
    rt.retune(dr.validate(dict(kind="trigger", source="beat", decay_ms=1000)))
    assert rt.y == 0.0
    assert rt.step(1 / 60, sig(beat=5.5)) == 0.0                                 # first beat seen only arms
    rt.retune(dr.validate(dict(kind="trigger", source="kick", decay_ms=1000)))
    assert rt.step(1 / 60, sig(kick=1.0)) == pytest.approx(1.0)                  # the first kick is not missed
    rt.retune(dr.validate(dict(kind="trigger", source="kick", decay_ms=500)))     # same source: state kept
    assert rt.step(1 / 60, sig(kick=1.0)) < 1.0 and rt.step(1 / 60, sig(kick=1.0)) < 1.0


def test_retune_free_lfo_sync_change_resets_the_phase():
    rt = dr.DriverRuntime(dr.validate(dict(kind="lfo", shape="saw", sync="free", rate_hz=1.0)))
    for _ in range(10):
        rt.step(0.01, sig())
    rt.retune(dr.validate(dict(kind="lfo", shape="saw", sync="beat", rate_beats=4.0)))
    rt.retune(dr.validate(dict(kind="lfo", shape="saw", sync="free", rate_hz=1.0)))
    assert rt.step(0.01, sig()) == pytest.approx(0.01)


def test_onset_counters_fire_on_each_increase():
    rt = dr.DriverRuntime(dr.validate(dict(kind="trigger", source="kick", decay_ms=1)))
    out = [rt.step(1 / 60, sig(kick=1.0, kick_n=n)) for n in (5, 5, 6, 6, 8)]
    assert [o == pytest.approx(1.0) for o in out] == [False, False, True, False, True]


def test_onset_counter_catches_hits_the_edge_rule_missed_and_rearms_after_a_restart():
    rt = dr.DriverRuntime(dr.validate(dict(kind="trigger", source="snare", decay_ms=1)))
    rt.step(1 / 60, sig(snare=1.0, snare_n=1))
    assert rt.step(1 / 60, sig(snare=1.0, snare_n=2)) == pytest.approx(1.0)       # signal never dropped below 0.5
    assert rt.step(1 / 60, sig(snare=0.0, snare_n=0)) != pytest.approx(1.0)        # restart: re-arm, no fire
    assert rt.step(1 / 60, sig(snare=0.0, snare_n=1)) == pytest.approx(1.0)
    for src in ("hat", "onset"):
        r = dr.DriverRuntime(dr.validate(dict(kind="trigger", source=src, decay_ms=1)))
        r.step(1 / 60, {src + "_n": 3.0})
        assert r.step(1 / 60, {src + "_n": 4.0}) == pytest.approx(1.0)


def test_counter_absent_falls_back_to_the_edge_rule():
    rt = dr.DriverRuntime(dr.validate(dict(kind="trigger", source="hat", decay_ms=1)))
    rt.step(1 / 60, sig(hat=0.0))
    assert rt.step(1 / 60, sig(hat=1.0)) == pytest.approx(1.0)


def test_bar_trigger_reads_beats_per_bar():
    rt = dr.DriverRuntime(dr.validate(dict(kind="trigger", source="bar", decay_ms=50)))
    rt.step(1 / 60, sig(beat=2.5, beats_per_bar=3.0))
    assert rt.step(1 / 60, sig(beat=3.2, beats_per_bar=3.0)) == pytest.approx(1.0)
    rt = dr.DriverRuntime(dr.validate(dict(kind="trigger", source="bar", decay_ms=50)))
    rt.step(1 / 60, sig(beat=2.5, beats_per_bar=float("nan")))                     # junk reads as 4
    assert rt.step(1 / 60, sig(beat=3.2, beats_per_bar=0.0)) == 0.0
    assert rt.step(1 / 60, sig(beat=4.1)) == pytest.approx(1.0)


def test_extreme_beat_does_not_raise():
    for kind in ("lfo", "step", "trigger"):
        spec = dr.default_spec(kind)
        if kind == "trigger":
            spec = dict(kind="trigger", source="bar")
        rt = dr.DriverRuntime(dr.validate(spec))
        for b in (1e307, -1e307, 1e13, 10 ** 300):
            assert 0.0 <= rt.step(1 / 60, sig(beat=b)) <= 1.0
    assert 0.0 <= run(dict(kind="lfo", rate_beats=1 / 64), sig(beat=1e307)) <= 1.0
    assert 0.0 <= run(dict(kind="step", steps=[0.2, 0.9], rate_beats=1 / 64), sig(beat=1e307)) <= 1.0
    assert run(dict(kind="lfo", shape="saw", rate_beats=4.0), sig(beat=1e13)) == run(
        dict(kind="lfo", shape="saw", rate_beats=4.0), sig(beat=0.0))


def test_free_lfo_random_sequence_continues_across_a_million_cycles():
    spec = dr.validate(dict(kind="lfo", shape="random", sync="free", rate_hz=1.0, seed=7))
    rt = dr.DriverRuntime(spec)
    rt._free_n = 10 ** 6 - 2
    seen = []
    for _ in range(4):
        seen.append(rt.step(1.0, sig()))                                          # one cycle per step
    assert seen == [dr._hash01(7, n) for n in range(10 ** 6 - 1, 10 ** 6 + 3)]
    rt2 = dr.DriverRuntime(dr.validate(dict(kind="lfo", shape="saw", sync="free", rate_hz=1.0)))
    for _ in range(2500):
        rt2.step(0.1, sig())
    assert rt2.step(0.1, sig()) == pytest.approx(0.1 * 2501 % 1.0, abs=1e-6)


def test_wrapped_params_stay_in_the_half_open_range():
    assert HUE.clean(-1e-17) < 1.0 and HUE.clean(-1e-17) >= 0.0
    assert HUE.clean(1.0) == math.nextafter(1.0, 0.0) < 1.0
    assert HUE.clean(2.0) == 0.0 and HUE.clean(0.0) == 0.0
    for v in (-1e-300, -5e-17, 1.0 - 1e-17, 7.0, -3.0, 1e18):
        assert 0.0 <= HUE.clean(v) < 1.0
    angle = pm.Param("angle", -180.0, 180.0, 0.0, wrap=True)
    assert angle.clean(180.0) < 180.0 and angle.clean(-180.0) == -180.0 and angle.clean(-1e-300) < 0.0 + 1e-299
    spec = dr.validate(dict(kind="audio", source="low", mode="range", lo=0.0, hi=1.0))
    assert pm.evaluate(HUE, 0.0, [(spec, 1.0)]) < 1.0


def test_signals_may_be_any_mapping():
    from collections import ChainMap
    s = ChainMap(dict(low=0.7), dict(beat=2.0, bpm=120.0))
    assert run(dict(kind="audio", source="low"), s) == pytest.approx(0.7)
    assert run(dict(kind="lfo", shape="saw", rate_beats=4.0), s) == pytest.approx(0.5)


def test_peek_does_not_advance_and_revision_counts_edits():
    b = bank()
    assert b.peek() == b.values(0.0, sig())
    r0 = b.revision
    b.set_base("opacity", 0.5)
    b.add_driver("scale", dict(kind="lfo", shape="saw", sync="free", rate_hz=1.0, mode="range", lo=0.0, hi=1.0))
    assert b.revision > r0
    before = b.peek()
    assert before["scale"] == pytest.approx(0.1)                                   # driver output 0 before any step
    v = b.values(0.25, sig())
    assert b.peek() == v and b.peek() == v
    assert b.values(0.25, sig())["scale"] > v["scale"]                              # peeking did not move the follower
    r = b.revision
    b.update_driver("scale", 0, dict(kind="lfo", shape="saw", sync="free", rate_hz=2.0))
    b.remove_driver("scale", 0)
    b.load_json({})
    assert b.revision >= r + 3
    r = b.revision
    b.values(1 / 60, sig())
    b.peek()
    assert b.revision == r


# ================================================================ review 2026-12-06 (second reviewer)

def test_l2_bank_copies_of_drivers_do_not_share_nested_lists():
    b = bank()
    b.add_driver("opacity", dict(kind="step", steps=[0.1, 0.2, 0.3]))
    b.add_driver("opacity", dict(kind="clip", points=[[0, 0], [1, 1]]))
    for copy_ in (b.drivers("opacity"), b.to_json()["opacity"]["drivers"]):
        copy_[0]["steps"].append(0.9)
        copy_[0]["steps"][0] = 0.99
        copy_[1]["points"][0][1] = 0.5
        copy_[1]["points"].append([1.0, 1.0])
    assert b.drivers("opacity")[0]["steps"] == [0.1, 0.2, 0.3]
    assert b.drivers("opacity")[1]["points"] == [[0.0, 0.0], [1.0, 1.0]]


def test_values_can_evaluate_a_subset_of_controls_and_steps_each_driver_once():
    b = bank()
    b.add_driver("scale", dict(kind="lfo", mode="range", sync="beat", rate_beats=4.0))
    first = b.values(0.0, dict(beat=1.0), names=("opacity",))
    assert set(first) == {"opacity"}
    assert b.meters()["scale"][0] == 0.0                  # scale's driver was not stepped
    rest = b.values(0.0, dict(beat=1.0), names=[n for n in b.params if n != "opacity"])
    assert set(rest) == {"scale", "folds"} and b.meters()["scale"][0] != 0.0
    assert set(b.values(0.0, dict(beat=1.0))) == set(b.params)


# ------------------------------------------------------------------ breath: a weighted, breathing follower
# (after the research on Johnathan Singer's ambient sets: sound moves the picture like breath, never like a twitch,
# and the picture keeps breathing when the music is silent)
def breath(**kw):
    return dr.validate(dict(dict(kind="breath", source="low", drift=0.0), **kw))


def follow(spec, level, seconds, fps=60, rt=None):
    rt = rt or dr.DriverRuntime(spec)
    out = []
    for _ in range(int(round(seconds * fps))):
        out.append(rt.step(1 / fps, sig(low=level)))
    return out, rt


def test_breath_validates_with_defaults_and_is_idempotent():
    s = dr.validate(dict(kind="breath"))
    assert s["source"] == "low" and 0.1 <= s["weight_s"] <= 4.0 and 0.0 <= s["bounce"] <= 1.0
    assert s["exhale"] >= 1.0 and 0.0 <= s["drift"] <= 1.0 and s["drift_s"] >= 4.0
    assert dr.validate(s) == s
    assert dr.validate(dr.default_spec("breath"))["kind"] == "breath"
    wild = dr.validate(dict(kind="breath", weight_s=1e9, bounce=-3, exhale=float("nan"), drift=7, drift_s=0, seed="x"))
    assert wild["weight_s"] == 4.0 and wild["bounce"] == 0.0 and wild["drift"] == 1.0 and wild["drift_s"] == 4.0
    with pytest.raises(ValueError):
        dr.validate(dict(kind="breath", source="kick"))


def test_breath_starts_from_rest_and_arrives_in_its_weight():
    """A sudden loud bass does not snap the picture: the first frame barely moves (no jump in speed), the rise is
    smooth, and about 90 % of the way is covered after `weight_s`."""
    out, _ = follow(breath(weight_s=0.6, bounce=0.0), 1.0, 1.2)
    assert out[0] < 0.02                                         # an audio follower with no attack would be at 1.0
    steps = [b - a for a, b in zip(out, out[1:])]
    assert min(steps) >= -1e-9                                   # no overshoot, no wobble with bounce 0
    assert max(abs(b - a) for a, b in zip(steps, steps[1:])) < 0.015   # the speed itself changes smoothly
    assert out[35] == pytest.approx(0.9, abs=0.05)               # 0.6 s
    assert out[-1] > 0.98


def test_breath_bounce_overshoots_a_little_and_settles():
    out, _ = follow(breath(weight_s=0.5, bounce=1.0), 0.5, 4.0)
    assert 0.53 < max(out) < 0.75
    assert out[-1] == pytest.approx(0.5, abs=0.01)


def test_breath_lets_go_more_slowly_than_it_takes_in():
    spec = breath(weight_s=0.4, bounce=0.0, exhale=3.0)
    up, rt = follow(spec, 1.0, 3.0)
    t_up = next(i for i, v in enumerate(up) if v >= 0.9) / 60
    down, _ = follow(spec, 0.0, 6.0, rt=rt)
    t_down = next(i for i, v in enumerate(down) if v <= 0.1) / 60
    assert t_down > 2.0 * t_up
    assert min(down) >= 0.0


def test_breath_is_frame_rate_independent_and_survives_bad_frames():
    spec = breath(weight_s=0.7, bounce=0.6)
    a, _ = follow(spec, 0.8, 1.0, fps=30)
    b, _ = follow(spec, 0.8, 1.0, fps=120)
    assert a[-1] == pytest.approx(b[-1], abs=0.02) and a[14] == pytest.approx(b[59], abs=0.03)
    rt = dr.DriverRuntime(spec)
    for dt in (float("nan"), -1.0, 1e9, 0.0, 5.0, 1 / 60):
        v = rt.step(dt, sig(low=1.0))
        assert math.isfinite(v) and 0.0 <= v <= 1.0


def test_breath_keeps_breathing_in_silence_slowly_and_repeatably():
    spec = breath(drift=0.3, drift_s=12.0, seed=5)
    out, _ = follow(spec, 0.0, 60.0)
    assert max(out) <= 0.3 + 1e-6 and min(out) >= 0.0
    assert max(out) - min(out) > 0.15                            # it really moves
    calm = out[180:]                                             # after it has risen from rest to the wave
    assert max(abs(b - a) for a, b in zip(calm, calm[1:])) < 0.003   # never faster than a slow breath
    again, _ = follow(spec, 0.0, 60.0)
    assert out == again
    other, _ = follow(breath(drift=0.3, drift_s=12.0, seed=6), 0.0, 60.0)
    assert max(abs(a - b) for a, b in zip(out, other)) > 0.05
    # the two slow waves never line up into an obvious repeat within a few minutes
    long, _ = follow(spec, 0.0, 240.0, fps=10)
    first, later = long[:600], long[1200:1800]
    assert max(abs(a - b) for a, b in zip(first, later)) > 0.05


def test_breath_sound_rides_on_top_of_the_drift_and_an_edit_does_not_jump():
    spec = breath(drift=0.25, weight_s=0.5)
    quiet, rt = follow(spec, 0.0, 5.0)
    loud, _ = follow(spec, 1.0, 5.0, rt=rt)
    assert loud[-1] > 0.75 >= max(quiet)                         # sound owns the upper part of the range
    before = rt.out
    rt.retune(dr.validate(dict(spec, weight_s=1.5, bounce=0.4)))
    assert abs(rt.step(1 / 60, sig(low=1.0)) - before) < 0.02
