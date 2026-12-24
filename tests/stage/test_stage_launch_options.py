"""Clip, layer and column launch options measured in Resolume Arena (research/resolume_blackbox_study_2026-12-06.md):
play modes, finer launch units with overrides, transition length in seconds, transition progress as a driver source,
in / out points and rate, trigger styles, layer options, and the deterministic autopilot. Pure Python."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from stage import model as md  # noqa: E402
from stage import transport as tp  # noqa: E402


def clip(name, beats=4.0, frames=48, fps=24.0):
    return dict(id=f"id-{name}", name=name, beats=beats, frames=frames, fps=fps)


def clk(beat, bpm=120.0, epoch=0):
    return dict(beat=beat, bpm=bpm, epoch=epoch)


def setup(cells=((0, 0, "a"), (0, 1, "b"), (0, 2, "c"), (1, 0, "d")), layers=2, cut=True, seed=1):
    c = md.Composition.new(layers=layers, columns=4)
    for layer, col, name in cells:
        c.apply(dict(cmd="slot_set", deck=0, layer=layer, column=col, clip=clip(name)))
    if cut:
        for i in range(layers):
            c.apply(dict(cmd="layer_set", layer=i, transition=dict(kind="cut", beats=0)))
    t = tp.Transport(c, seed=seed)
    t.tick(1 / 60, clk(0.0), {})
    return c, t


def draws(plan, layer=0):
    return [l for l in plan["layers"] if l["layer"] == layer][0]["draws"]


def pos_at(t, beat, layer=0, dt=1 / 60, **kw):
    d = draws(t.tick(dt, clk(beat, **kw), {}), layer)
    return d[0]["position"] if d else None


def run(t, start, end, step=0.05, layer=0):
    """Tick from start to end (inclusive) in small steps; return [(beat, draws)]."""
    out, b = [], start
    while b <= end + 1e-9:
        out.append((b, draws(t.tick(1 / 60, clk(b), {}), layer)))
        b = round(b + step, 6)
    return out


def opts(c, col=0, layer=0, **kw):
    c.apply(dict(cmd="slot_opts", deck=0, layer=layer, column=col, **kw))


# ================================================================ 1. play modes

def test_play_mode_is_a_validated_slot_option_saved_and_undoable():
    c, _ = setup()
    assert c.slot(0, 0, 0).play == "loop"
    opts(c, play="bounce")
    assert c.slot(0, 0, 0).play == "bounce"
    with pytest.raises(ValueError, match="play mode"):
        opts(c, play="pingpong")
    assert c.slot(0, 0, 0).play == "bounce"
    back = md.Composition.from_json(json.loads(json.dumps(c.to_json())))
    assert back.slot(0, 0, 0).play == "bounce"
    c.undo()
    assert c.slot(0, 0, 0).play == "loop"
    assert c.state()["decks"][0]["slots"]["0:0"]["play"] == "loop"     # the panel sees it in the structure


def test_loop_is_todays_behaviour():
    c, t = setup()
    t.launch_cell(0, 0, 0, "now")
    assert pos_at(t, 0.0) == pytest.approx(0.0)
    assert pos_at(t, 5.0) == pytest.approx(0.25)


def test_bounce_is_a_triangle_one_loop_length_per_leg():
    c, t = setup()
    opts(c, play="bounce")
    t.launch_cell(0, 0, 0, "now")
    pos_at(t, 0.0)
    assert pos_at(t, 2.0) == pytest.approx(0.5)
    assert pos_at(t, 5.0) == pytest.approx(0.75)        # second leg runs back
    assert pos_at(t, 7.0) == pytest.approx(0.25)
    assert pos_at(t, 9.0) == pytest.approx(0.25)        # and forward again


def test_random_jumps_to_a_beat_aligned_frame_on_each_loop_boundary_and_is_seeded():
    def positions(seed):
        c, t = setup(seed=seed)
        opts(c, play="random")
        t.launch_cell(0, 0, 0, "now")
        pos_at(t, 0.0)
        return [pos_at(t, b) for b in [0.5 + 0.5 * i for i in range(64)]]
    a, b = positions(7), positions(7)
    assert a == b                                        # deterministic for a seed
    first = a[:7]                                        # beats 0.5 .. 3.5: the first loop plays from the start
    assert first == pytest.approx([(0.5 + 0.5 * i) / 4.0 for i in range(7)])
    offsets = set()
    for i, p in enumerate(a):
        beat = 0.5 + 0.5 * i
        off = (p - (beat % 4.0) / 4.0) % 1.0             # what the jump added: a whole number of clip beats
        k = round(off * 4.0)
        assert off == pytest.approx(k / 4.0, abs=1e-6) or off == pytest.approx(1.0, abs=1e-6)
        offsets.add(k % 4)
    assert len(offsets) > 1                              # it does jump


def test_once_hold_holds_the_last_frame_and_stays_playing():
    c, t = setup()
    opts(c, play="once_hold")
    t.launch_cell(0, 0, 0, "now")
    pos_at(t, 0.0)
    assert pos_at(t, 2.0) == pytest.approx(0.5)
    d = draws(t.tick(1 / 60, clk(6.0), {}))
    assert d[0]["frame"] == 47 and t.state()["playing"]["0"]["cell"] == [0, 0]
    assert draws(t.tick(1 / 60, clk(20.0), {}))[0]["frame"] == 47


def test_once_hold_backward_holds_the_first_frame():
    c, t = setup()
    opts(c, play="once_hold", direction="backward")
    t.launch_cell(0, 0, 0, "now")
    pos_at(t, 0.0)
    assert pos_at(t, 1.0) == pytest.approx(0.75)
    assert draws(t.tick(1 / 60, clk(5.0), {}))[0]["frame"] == 0


def test_once_clear_clears_the_layer_at_the_end_of_one_loop():
    c, t = setup()
    opts(c, play="once_clear")
    t.launch_cell(0, 0, 0, "now")
    pos_at(t, 0.0)
    assert draws(t.tick(1 / 60, clk(3.9), {}))[0]["name"] == "a"
    assert draws(t.tick(1 / 60, clk(4.05), {})) == []
    assert "0" not in t.state()["playing"]


def test_once_clear_goes_through_the_layers_transition():
    c, t = setup()
    c.apply(dict(cmd="layer_set", layer=0, transition=dict(kind="fade", beats=1.0)))
    opts(c, play="once_clear")
    t.launch_cell(0, 0, 0, "now", transition=dict(kind="cut"))
    pos_at(t, 0.0)
    t.tick(1 / 60, clk(3.95), {})
    d = draws(t.tick(1 / 60, clk(4.0), {}))
    assert len(d) == 1 and d[0]["frame"] == 47           # the last frame, fading out
    d = draws(t.tick(1 / 60, clk(4.5), {}))
    assert d[0]["opacity"] == pytest.approx(0.5, abs=0.02)
    assert draws(t.tick(1 / 60, clk(5.1), {})) == []


def test_once_follows_the_sync_mode_half_takes_twice_as_long():
    c, t = setup()
    opts(c, play="once_clear", sync="half")
    t.launch_cell(0, 0, 0, "now")
    pos_at(t, 0.0)
    assert pos_at(t, 7.9) == pytest.approx(7.9 / 8.0)
    assert draws(t.tick(1 / 60, clk(8.05), {})) == []


def test_once_restart_action_replays_a_held_clip():
    c, t = setup()
    opts(c, play="once_hold", actions=[dict(on="bar", do="restart")])
    t.launch_cell(0, 0, 0, "now")
    pos_at(t, 0.0)
    pos_at(t, 3.0)
    assert pos_at(t, 4.0 + 1 / 60) < 0.05                 # the bar line restarted it


def test_play_modes_compose_with_a_resync():
    c, t = setup()
    opts(c, play="once_hold")
    t.launch_cell(0, 0, 0, "now")
    pos_at(t, 0.0)
    pos_at(t, 2.0)
    assert pos_at(t, 0.0, epoch=1) == pytest.approx(0.5)   # a once clip keeps what it has played across a jump


def test_bounce_direction_is_still_read_as_bounce_play():
    c, t = setup()
    opts(c, direction="bounce")
    t.launch_cell(0, 0, 0, "now")
    pos_at(t, 0.0)
    assert pos_at(t, 5.0) == pytest.approx(0.75)


def test_pending_copy_on_next_carries_the_play_mode_and_commits_it():
    c, t = setup()
    t.launch_cell(0, 0, 0, "now")
    t.tick(1 / 60, clk(0.1), {})
    c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, play="once_hold", adjust="next"))
    assert c.slot(0, 0, 0).play == "loop" and c.pending_slot(c.slot(0, 0, 0).uid).play == "once_hold"
    c.adjust_commit()
    assert c.slot(0, 0, 0).play == "once_hold"


def assistant():
    from stage import assistant as a
    return a


def cell(**kw):
    return dict(cmd="slot_opts", deck=0, layer=0, column=0, **kw)


def test_the_assistant_can_set_the_play_mode_and_its_manual_lists_them():
    a = assistant()
    assert a.check_command(cell(play="once_hold"))["play"] == "once_hold"
    with pytest.raises(a._Bad):
        a.check_command(cell(play="pingpong"))
    assert "once_clear" in a.build_manual()


def test_meta_lists_the_play_modes():
    from stage import server
    assert "play_modes" in server.meta_extra() and list(md.PLAYS) == server.meta_extra()["play_modes"]


# ================================================================ 2. launch units and overrides

NEW_UNITS = ("quarter", "half", "2bars", "8bars")


def test_every_module_shares_one_list_of_launch_units():
    from stage import clock, engine, settings, midi, server
    want = ("now", "beat", "quarter", "half", "bar", "2bars", "4bars", "8bars", "phrase")
    assert clock.LAUNCH_UNITS == want
    assert tuple(engine._UNITS) == want and tuple(settings.UNITS) == want and tuple(midi.UNITS) == want
    assert tuple(server.UNITS) == want and tuple(assistant().UNITS) == want


@pytest.mark.parametrize("unit,beat,target", [("quarter", 5.3, 6.0), ("half", 5.3, 6.0), ("half", 6.0, 8.0),
                                               ("2bars", 5.3, 8.0), ("2bars", 8.0, 16.0), ("8bars", 5.3, 32.0),
                                               ("8bars", 33.0, 64.0)])
def test_new_units_fire_on_the_next_line_of_one_shared_grid(unit, beat, target):
    _, t = setup()
    t.tick(1 / 60, clk(beat), {})
    t.launch_cell(0, 0, 0, unit)
    assert t.state()["pending"]["target"] == pytest.approx(target)


def test_quarter_and_half_follow_the_bar_length():
    from stage.clock import Clock
    now = [0.0]
    ck = Clock(bpm=60.0, now=lambda: now[0], beats_per_bar=3)
    now[0] = 1.0
    ck.update(0)
    assert ck.next_boundary("quarter") == pytest.approx(1.5)
    assert ck.next_boundary("half") == pytest.approx(1.5)
    assert ck.next_boundary("2bars") == pytest.approx(6.0)
    assert ck.next_boundary("8bars") == pytest.approx(24.0)
    _, t = setup()
    t.tick(1 / 60, dict(clk(1.0), beats_per_bar=3, phrase_beats=12), {})
    t.launch_cell(0, 0, 0, "quarter")
    assert t.state()["pending"]["target"] == pytest.approx(1.5)


def test_column_and_clip_launch_unit_overrides_are_validated_saved_undoable_and_in_the_structure():
    c, _ = setup()
    c.apply(dict(cmd="column_set", deck=0, column=1, launch_unit="2bars"))
    opts(c, col=2, launch_unit="half")
    assert c.decks[0].column_opts(1)["launch_unit"] == "2bars" and c.slot(0, 0, 2).launch_unit == "half"
    assert c.decks[0].column_opts(0)["launch_unit"] is None and c.slot(0, 0, 0).launch_unit is None
    for bad in (dict(cmd="column_set", deck=0, column=1, launch_unit="fortnight"),
                dict(cmd="column_set", deck=0, column=9, launch_unit="bar"),
                dict(cmd="column_set", deck=0, column=1, colour="red"),
                dict(cmd="column_set", deck=0, column=1, launch_unit="now", target="next")):
        with pytest.raises(ValueError):
            c.apply(bad)
    with pytest.raises(ValueError, match="launch unit"):
        opts(c, col=2, launch_unit="fortnight")
    st = c.state()
    assert st["decks"][0]["column_opts"] == {"1": {"launch_unit": "2bars"}}
    assert st["decks"][0]["slots"]["0:2"]["launch_unit"] == "half"
    back = md.Composition.from_json(json.loads(json.dumps(c.to_json())))
    assert back.decks[0].column_opts(1)["launch_unit"] == "2bars" and back.slot(0, 0, 2).launch_unit == "half"
    c.undo()
    assert c.slot(0, 0, 2).launch_unit is None
    c.undo()
    assert c.decks[0].column_opts(1)["launch_unit"] is None
    c.redo()
    assert c.decks[0].column_opts(1)["launch_unit"] == "2bars"
    c.apply(dict(cmd="column_set", deck=0, column=1, launch_unit=None))
    assert c.state()["decks"][0]["column_opts"] == {}


def test_column_options_follow_column_removal():
    c, _ = setup()
    c.apply(dict(cmd="column_set", deck=0, column=2, launch_unit="8bars"))
    c.apply(dict(cmd="column_remove", deck=0, column=0))
    assert c.decks[0].column_opts(1)["launch_unit"] == "8bars" and c.decks[0].column_opts(2)["launch_unit"] is None
    c.apply(dict(cmd="column_remove", deck=0, column=1))
    assert c.state()["decks"][0]["column_opts"] == {}


def test_a_launch_with_no_unit_resolves_clip_then_column_then_the_global_unit():
    c, t = setup()
    t.tick(1 / 60, clk(5.3), {})
    t.launch_unit = "beat"
    t.launch_cell(0, 0, 0)
    assert t.state()["pending"]["target"] == pytest.approx(6.0)               # global
    c.apply(dict(cmd="column_set", deck=0, column=0, launch_unit="2bars"))
    t.launch_cell(0, 0, 0)
    assert t.state()["pending"]["target"] == pytest.approx(8.0)               # column
    opts(c, col=0, launch_unit="8bars")
    t.launch_cell(0, 0, 0)
    assert t.state()["pending"]["target"] == pytest.approx(32.0)              # clip
    t.launch_cell(0, 0, 0, "half")
    assert t.state()["pending"]["target"] == pytest.approx(6.0)               # an explicit unit wins
    assert t.resolve_unit(0, 0, 0, None) == "8bars" and t.resolve_unit(0, 0, 1, None) == "beat"


def test_go_with_no_unit_resolves_each_cued_cell_on_its_own():
    c, t = setup()
    t.tick(1 / 60, clk(5.3), {})
    t.launch_unit = "bar"
    opts(c, col=0, layer=1, launch_unit="8bars")
    t.cue_column(0, 0)
    t.go()
    targets = sorted(p["target"] for p in t.state()["pending_all"])
    assert targets == [8.0, 32.0]


def test_engine_and_midi_settings_accept_the_new_units(tmp_path):
    from stage.engine import Engine
    eng = Engine(tmp_path / "lib", tmp_path / "state", now=lambda: 0.0)
    try:
        eng.submit(dict(cmd="settings", launch_unit="2bars"))
        eng.frame(1 / 60)
        assert eng.live()["settings"]["launch_unit"] == "2bars"
        eng.submit(dict(cmd="column_set", deck=0, column=0, launch_unit="half"))
        eng.frame(1 / 60)
        assert json.loads(eng.structure()[1])["comp"]["decks"][0]["column_opts"] == {"0": {"launch_unit": "half"}}
    finally:
        eng.close()
    from stage import midi
    assert "8bars" in midi.LAUNCH_UNITS and "panel" in midi.LAUNCH_UNITS


# ================================================================ 3. transition length in seconds, per-clip transition

def test_a_transition_has_a_unit_beats_by_default_or_seconds():
    t = md.clean_transition(dict(kind="fade", beats=2))
    assert t["unit"] == "beats" and t["beats"] == 2.0 and t["seconds"] == 1.0
    t = md.clean_transition(dict(kind="fade", unit="seconds", seconds=2.5))
    assert t["unit"] == "seconds" and t["seconds"] == 2.5
    for bad in (dict(kind="fade", unit="bars"), dict(kind="fade", unit="seconds", seconds=-1),
                dict(kind="fade", unit="seconds", seconds=61)):
        with pytest.raises(ValueError):
            md.clean_transition(bad)


def run_fade(bpm, tr):
    c, t = setup()
    c.apply(dict(cmd="layer_set", layer=0, transition=tr))
    t.launch_cell(0, 0, 0, "now")
    beat, out = 0.0, []
    t.tick(0.1, clk(beat, bpm=bpm), {})
    for _ in range(12):
        beat += 0.1 * bpm / 60.0
        out.append(draws(t.tick(0.1, clk(beat, bpm=bpm), {}))[0]["opacity"])
    return out


def test_a_seconds_transition_takes_the_same_time_at_any_tempo():
    slow = run_fade(120.0, dict(kind="fade", unit="seconds", seconds=1.0))
    fast = run_fade(240.0, dict(kind="fade", unit="seconds", seconds=1.0))
    assert slow == pytest.approx(fast)
    assert slow[4] == pytest.approx(0.5) and slow[9] == pytest.approx(1.0)
    beats = run_fade(240.0, dict(kind="fade", beats=2.0))                  # beats: twice as fast at twice the tempo
    assert beats[4] == pytest.approx(1.0)


def test_a_seconds_transition_counts_the_time_since_a_late_launch_line():
    c, t = setup()
    c.apply(dict(cmd="layer_set", layer=0, transition=dict(kind="fade", unit="seconds", seconds=1.0)))
    t.launch_cell(0, 0, 0, "bar")
    t.tick(0.1, clk(3.9), {})
    d = draws(t.tick(0.1, clk(4.5), {}))                                    # half a beat late at 120 = 0.25 s
    assert d[0]["opacity"] == pytest.approx(0.25)


def test_a_clip_can_override_the_layers_transition():
    c, t = setup()
    opts(c, col=1, transition=dict(kind="fade", beats=2.0))
    assert c.slot(0, 0, 1).transition["beats"] == 2.0 and c.slot(0, 0, 0).transition is None
    t.launch_cell(0, 0, 0, "now")
    t.tick(1 / 60, clk(0.0), {})
    t.tick(1 / 60, clk(1.0), {})
    t.launch_cell(0, 0, 1, "now")
    t.tick(1 / 60, clk(1.0), {})
    d = draws(t.tick(1 / 60, clk(2.0), {}))
    assert [x["name"] for x in d] == ["a", "b"] and d[1]["opacity"] == pytest.approx(0.5)
    t.launch_cell(0, 0, 0, "now", transition=dict(kind="cut"))             # an explicit transition still wins
    assert [x["name"] for x in draws(t.tick(1 / 60, clk(3.0), {}))] == ["a"]
    opts(c, col=1, transition=None)
    assert c.slot(0, 0, 1).transition is None
    with pytest.raises(ValueError):
        opts(c, col=1, transition=dict(kind="swirl"))
    a = assistant()
    assert a.check_command(cell(transition=None))["transition"] is None
    assert a.check_command(cell(transition=dict(kind="fade", unit="seconds", seconds=2)))["transition"]["unit"] == "seconds"


# ================================================================ 4. transition progress as a driver source

def test_transition_driver_spec_is_validated():
    from stage import drivers as dr
    s = dr.validate(dict(kind="transition"))
    assert (s["source"], s["shape"]) == ("layer", "ramp")
    assert dr.validate(dr.default_spec("transition"))["shape"] == "peak"
    assert dr.validate(dict(kind="transition", source="comp", shape="peak"))["source"] == "comp"
    for bad in (dict(kind="transition", source="deck"), dict(kind="transition", shape="sine")):
        with pytest.raises(ValueError):
            dr.validate(bad)


def test_transition_driver_reads_ramp_or_peak():
    from stage import drivers as dr
    ramp = dr.DriverRuntime(dr.validate(dict(kind="transition")))
    peak = dr.DriverRuntime(dr.validate(dict(kind="transition", shape="peak")))
    comp = dr.DriverRuntime(dr.validate(dict(kind="transition", source="comp")))
    for p, r, k in ((0.0, 0.0, 0.0), (0.25, 0.25, 0.5), (0.5, 0.5, 1.0), (0.75, 0.75, 0.5)):
        sig = dict(transition=p, comp_transition=0.9)
        assert ramp.step(0.01, sig) == pytest.approx(r) and peak.step(0.01, sig) == pytest.approx(k)
        assert comp.step(0.01, sig) == pytest.approx(0.9)


def drive(c, path, **spec):
    c.apply(dict(cmd="driver_add", path=path, spec=dict(kind="transition", mode="range", lo=0.0, hi=1.0, **spec)))


def test_a_layer_control_follows_its_own_layers_transition_and_reads_zero_when_idle():
    c, t = setup()
    c.apply(dict(cmd="layer_set", layer=0, transition=dict(kind="fade", beats=2.0)))
    drive(c, "layer/0/opacity")
    drive(c, "layer/1/opacity")
    t.launch_cell(0, 0, 0, "now")
    plan = t.tick(1 / 60, clk(0.0), {})
    plan = t.tick(1 / 60, clk(1.0), {})
    assert plan["layers"][0]["opacity"] == pytest.approx(0.5)
    assert plan["layers"][1]["opacity"] == pytest.approx(0.0)              # layer 1 has no transition running
    plan = t.tick(1 / 60, clk(2.5), {})
    assert plan["layers"][0]["opacity"] == pytest.approx(0.0)              # done: idle reads 0


def test_a_clip_control_can_peak_mid_transition():
    c, t = setup()
    c.apply(dict(cmd="layer_set", layer=0, transition=dict(kind="fade", unit="seconds", seconds=1.0)))
    drive(c, "clip/0/0/0/scale", shape="peak")
    t.launch_cell(0, 0, 0, "now")
    t.tick(0.25, clk(0.0), {})
    assert draws(t.tick(0.25, clk(0.5), {}))[0]["values"]["scale"] == pytest.approx(0.1 + 0.5 * 3.9)
    assert draws(t.tick(0.25, clk(1.0), {}))[0]["values"]["scale"] == pytest.approx(4.0)


def test_comp_level_reads_the_most_recent_column_launch():
    c, t = setup()
    for i in range(2):
        c.apply(dict(cmd="layer_set", layer=i, transition=dict(kind="fade", beats=2.0 + 2.0 * i)))
    drive(c, "comp/master", source="comp")
    t.cue_column(0, 0)
    t.go("now")
    t.tick(1 / 60, clk(0.0), {})
    assert t.tick(1 / 60, clk(1.0), {})["master"] == pytest.approx(0.25)    # the slower layer decides (min of the two)
    assert t.tick(1 / 60, clk(3.0), {})["master"] == pytest.approx(0.75)
    assert t.tick(1 / 60, clk(4.5), {})["master"] == pytest.approx(0.0)
    t.launch_cell(0, 0, 1, "now")                                            # a single-cell launch is not a column launch
    t.tick(1 / 60, clk(4.5), {})
    assert t.tick(1 / 60, clk(5.0), {})["master"] == pytest.approx(0.0)


def test_meta_and_manual_know_the_transition_driver():
    from stage import drivers as dr
    assert "transition" in dr.KINDS and dr.TRANSITION_SOURCES == ("layer", "comp") and dr.TRANSITION_SHAPES == ("ramp", "peak")
    assert "peak" in assistant().build_manual()
    from stage import looks
    assert "transition" in looks.driver_phrase(dr.validate(dict(kind="transition")))


# ================================================================ 5. in / out points and rate

def test_in_and_out_points_make_a_shorter_loop_at_the_same_picture_speed():
    c, t = setup()
    opts(c, loop_in=0.25, loop_out=0.75)
    s = c.slot(0, 0, 0)
    assert (s.loop_in, s.loop_out) == (0.25, 0.75)
    t.launch_cell(0, 0, 0, "now")
    assert pos_at(t, 0.0) == pytest.approx(0.25)
    assert pos_at(t, 1.0) == pytest.approx(0.5)
    assert pos_at(t, 2.0) == pytest.approx(0.25)                 # the 2 beat window loops on the beat
    assert pos_at(t, 3.5) == pytest.approx(0.625)


def test_in_and_out_can_be_given_in_beats():
    c, _ = setup()
    opts(c, in_beats=1.0, out_beats=3.0)
    s = c.slot(0, 0, 0)
    assert (s.loop_in, s.loop_out) == (0.25, 0.75)
    assert c.state()["decks"][0]["slots"]["0:0"]["loop_in"] == 0.25


@pytest.mark.parametrize("bad", [dict(loop_in=0.5, loop_out=0.5), dict(loop_in=0.8), dict(loop_out=1.5),
                                 dict(loop_in=-0.1), dict(in_beats=3.0, out_beats=5.0), dict(loop_in=0.5, loop_out=0.51),
                                 dict(rate=0.05), dict(rate=9), dict(rate="fast"), dict(loop_in=0.2, in_beats=1.0)])
def test_bad_in_out_or_rate_is_refused_and_changes_nothing(bad):
    c, _ = setup()
    opts(c, loop_out=0.75)
    with pytest.raises(ValueError):
        opts(c, **bad)
    s = c.slot(0, 0, 0)
    assert (s.loop_in, s.loop_out, s.rate) == (0.0, 0.75, 1.0)


def test_bounce_and_random_stay_inside_the_window():
    c, t = setup()
    opts(c, play="bounce", loop_in=0.5, loop_out=1.0)
    t.launch_cell(0, 0, 0, "now")
    pos_at(t, 0.0)
    assert pos_at(t, 1.0) == pytest.approx(0.75)
    assert pos_at(t, 3.0) == pytest.approx(0.75)                 # on the way back
    opts(c, play="random")
    for b in (4.5, 6.5, 8.5, 10.5, 12.5):
        assert 0.5 <= pos_at(t, b) < 1.0


def test_free_rate_runs_from_a_tenth_to_eight_times():
    c, t = setup()
    opts(c, sync="free", rate=0.5)                               # 48 frames at 24 fps: 2 s, at half rate 4 s
    t.launch_cell(0, 0, 0, "now")
    t.tick(1.0, clk(0.0), {})
    assert pos_at(t, 2.0, dt=1.0) == pytest.approx(0.25)
    opts(c, rate=8.0)
    assert pos_at(t, 2.0, dt=0.125) == pytest.approx(0.5)         # 1.125 s played, loops of 0.25 s
    opts(c, rate=0.1)
    assert c.slot(0, 0, 0).rate == 0.1


def test_synced_rate_snaps_to_a_power_of_two_so_the_loop_stays_on_the_beat():
    c, t = setup()
    opts(c, rate=3.0)                                            # read as 4: a 4 beat clip loops every beat
    assert tp.effective_rate(c.slot(0, 0, 0)) == 4.0
    t.launch_cell(0, 0, 0, "now")
    pos_at(t, 0.0)
    assert pos_at(t, 0.5) == pytest.approx(0.5)
    assert pos_at(t, 1.25) == pytest.approx(0.25)
    opts(c, rate=0.3)
    assert tp.effective_rate(c.slot(0, 0, 0)) == 0.25
    opts(c, sync="free")
    assert tp.effective_rate(c.slot(0, 0, 0)) == 0.3


def test_the_assistant_checks_in_out_and_rate():
    a = assistant()
    assert a.check_command(cell(loop_in=0.25, loop_out=0.5, rate=2))["rate"] == 2
    for bad in (cell(rate=20), cell(loop_in=2)):
        with pytest.raises(a._Bad):
            a.check_command(bad)


# ================================================================ 6. trigger style

def playing(t, layer=0):
    p = t.state()["playing"].get(str(layer))
    return p["cell"] if p else None


def test_trigger_style_is_a_validated_slot_option():
    c, _ = setup()
    assert c.slot(0, 0, 0).trigger == "normal"
    opts(c, trigger="gate")
    assert c.slot(0, 0, 0).trigger == "gate"
    with pytest.raises(ValueError, match="trigger"):
        opts(c, trigger="piano")


def test_normal_launch_replaces_and_relaunches():
    c, t = setup()
    t.launch_cell(0, 0, 0, "now")
    t.tick(1 / 60, clk(0.5), {})
    t.launch_cell(0, 0, 0, "now")
    t.tick(1 / 60, clk(1.0), {})
    assert playing(t) == [0, 0]


def test_toggle_stops_the_playing_clip_on_its_unit_and_launches_otherwise():
    c, t = setup()
    opts(c, trigger="toggle")
    t.launch_cell(0, 0, 0, "now")
    t.tick(1 / 60, clk(0.5), {})
    assert playing(t) == [0, 0]
    t.launch_cell(0, 0, 0, "bar")
    t.tick(1 / 60, clk(3.9), {})
    assert playing(t) == [0, 0]
    t.tick(1 / 60, clk(4.05), {})
    assert playing(t) is None
    t.launch_cell(0, 0, 0, "bar")                       # a pending toggle launch pressed again is taken back
    t.launch_cell(0, 0, 0, "bar")
    assert t.state()["pending"] is None


def test_gate_plays_while_held():
    c, t = setup()
    opts(c, trigger="gate")
    t.launch_cell(0, 0, 0, "now", op="down")
    t.tick(1 / 60, clk(0.5), {})
    assert playing(t) == [0, 0]
    t.launch_cell(0, 0, 0, "bar", op="up")               # the release is immediate, whatever the unit
    t.tick(1 / 60, clk(0.6), {})
    assert playing(t) is None
    t.launch_cell(0, 0, 0, "bar", op="down")
    t.launch_cell(0, 0, 0, "bar", op="up")               # released before the line: nothing launches
    t.tick(1 / 60, clk(4.1), {})
    assert playing(t) is None and t.state()["pending"] is None


def test_a_gate_release_leaves_another_clip_alone_and_up_on_a_normal_clip_does_nothing():
    c, t = setup()
    opts(c, col=1, trigger="gate")
    t.launch_cell(0, 0, 0, "now")
    t.tick(1 / 60, clk(0.5), {})
    t.launch_cell(0, 0, 1, "now", op="up")               # cell 1 is not playing: its release changes nothing
    t.launch_cell(0, 0, 0, "now", op="up")               # a normal clip ignores releases
    t.tick(1 / 60, clk(0.6), {})
    assert playing(t) == [0, 0]
    with pytest.raises(ValueError):
        t.launch_cell(0, 0, 0, "now", op="hold")


def test_engine_launch_cell_carries_op(tmp_path):
    from stage.engine import Engine
    eng = Engine(tmp_path / "lib", tmp_path / "state", now=lambda: 0.0)
    try:
        eng.submit(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=clip("g")))
        eng.submit(dict(cmd="slot_opts", deck=0, layer=0, column=0, trigger="gate"))
        eng.submit(dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now", op="down"))
        eng.frame(1 / 60)
        eng.frame(1 / 60)
        assert "0" in eng.live()["transport"]["playing"]
        eng.submit(dict(cmd="launch_cell", deck=0, layer=0, column=0, op="up"))
        eng.frame(1 / 60)
        eng.frame(1 / 60)
        assert "0" not in eng.live()["transport"]["playing"]
        eng.submit(dict(cmd="launch_cell", deck=0, layer=0, column=0, op="sideways"))
        eng.frame(1 / 60)
        assert eng.live()["errors"][-1]["cmd"] == "launch_cell"
    finally:
        eng.close()
    a = assistant()
    assert a.check_command(dict(cmd="launch_cell", deck=0, layer=0, column=0, op="down"))["op"] == "down"
    assert a.check_command(cell(trigger="toggle"))["trigger"] == "toggle"


# ================================================================ 7. layer options and tempo

def test_layer_options_are_validated_saved_undoable_and_in_the_structure():
    c, _ = setup()
    l = c.layers[1]
    assert (l.ignore_column, l.fader_start) == (False, False)
    c.apply(dict(cmd="layer_set", layer=1, ignore_column=True, fader_start=True))
    assert (c.layers[1].ignore_column, c.layers[1].fader_start) == (True, True)
    with pytest.raises(ValueError):
        c.apply(dict(cmd="layer_set", layer=1, ignore_column="yes"))
    st = c.state()["layers"][1]
    assert st["ignore_column"] is True and st["fader_start"] is True
    back = md.Composition.from_json(json.loads(json.dumps(c.to_json())))
    assert back.layers[1].ignore_column and back.layers[1].fader_start
    c.undo()
    assert not c.layers[1].ignore_column


def test_a_column_launch_skips_a_layer_that_ignores_columns():
    c, t = setup(cells=((0, 0, "a"), (1, 0, "d"), (1, 1, "e")))
    c.apply(dict(cmd="layer_set", layer=1, ignore_column=True))
    t.launch_cell(0, 1, 1, "now")
    t.tick(1 / 60, clk(0.0), {})
    t.cue_column(0, 0)
    assert t.state()["cued"] == {"0": [0, 0]}
    t.go("now")
    t.tick(1 / 60, clk(0.5), {})
    assert playing(t, 0) == [0, 0] and playing(t, 1) == [0, 1]
    t.launch_cell(0, 1, 0, "now")                        # a single cell still launches on that layer
    t.tick(1 / 60, clk(0.6), {})
    assert playing(t, 1) == [0, 0]


def test_fader_start_restarts_the_clip_when_opacity_leaves_zero():
    c, t = setup()
    c.apply(dict(cmd="layer_set", layer=0, fader_start=True))
    t.launch_cell(0, 0, 0, "now")
    t.tick(1 / 60, clk(0.0), {})
    assert pos_at(t, 1.0) == pytest.approx(0.25)
    c.apply(dict(cmd="set", path="layer/0/opacity", value=0.0))
    assert pos_at(t, 2.0) == pytest.approx(0.5)
    c.apply(dict(cmd="set", path="layer/0/opacity", value=0.4))
    assert pos_at(t, 2.0 + 1 / 60) == pytest.approx(0.0)           # restarted on the frame the fader came up
    assert pos_at(t, 3.0) == pytest.approx((1.0 - 1 / 60) / 4.0)
    c.apply(dict(cmd="layer_set", layer=0, fader_start=False))
    c.apply(dict(cmd="set", path="layer/0/opacity", value=0.0))
    pos_at(t, 3.5)
    c.apply(dict(cmd="set", path="layer/0/opacity", value=1.0))
    assert pos_at(t, 4.0) > 0.4                                     # off: no restart


def test_clock_tempo_reaches_500_and_pauses_and_resumes():
    from stage.clock import BPM_MAX, Clock
    assert BPM_MAX == 500.0
    now = [100.0]
    ck = Clock(bpm=120.0, now=lambda: now[0])
    now[0] += 1.0
    assert ck.update(0).beat == pytest.approx(2.0)
    ck.pause()
    ck.update(0)
    now[0] += 3.0
    st = ck.update(0)
    assert st.beat == pytest.approx(2.0) and st.paused and ck.paused
    ck.resume()
    ck.update(0)
    now[0] += 0.5
    st = ck.update(0)
    assert st.beat == pytest.approx(3.0) and not st.paused and st.epoch == 0
    ck.set_bpm(480)
    ck.update(0)
    assert ck.bpm == 480.0


def test_engine_tempo_pause_and_resume_commands(tmp_path):
    from stage.engine import Engine
    now = [0.0]
    eng = Engine(tmp_path / "lib", tmp_path / "state", now=lambda: now[0])
    try:
        eng.submit(dict(cmd="tempo_pause"))
        eng.frame(1 / 60)
        b = eng.live()["clock"]["beat"]
        now[0] += 2.0
        eng.frame(1 / 60)
        assert eng.live()["clock"]["beat"] == pytest.approx(b) and eng.live()["clock"]["paused"] is True
        eng.submit(dict(cmd="tempo_resume"))
        eng.frame(1 / 60)
        now[0] += 0.5
        eng.frame(1 / 60)
        assert eng.live()["clock"]["beat"] == pytest.approx(b + 1.0) and eng.live()["clock"]["paused"] is False
        eng.submit(dict(cmd="bpm", value=450))
        eng.frame(1 / 60)
        assert eng.live()["clock"]["bpm"] == 450.0
    finally:
        eng.close()
    a = assistant()
    assert a.check_command(dict(cmd="tempo_pause")) == {"cmd": "tempo_pause"}
    assert a.check_command(dict(cmd="bpm", value=480))["value"] == 480
    assert a.check_command(dict(cmd="layer_set", layer=0, ignore_column=True, fader_start=False))["ignore_column"] is True


# ================================================================ 8. deterministic autopilot

def ap(c, layer=0, **kw):
    c.apply(dict(cmd="layer_set", layer=layer, autopilot=dict(kw)))


def walk(t, start, end, step=0.25):
    """[(beat, playing cell of layer 0)] every `step` beats."""
    out, b = [], start
    while b <= end + 1e-9:
        t.tick(1 / 60, clk(b), {})
        out.append((b, playing(t)))
        b += step
    return out


def first_change(seq, after_beat=0.0):
    prev = None
    for b, cellv in seq:
        if b > after_beat and prev is not None and cellv != prev:
            return b, cellv
        prev = cellv
    return None


def test_autopilot_options_are_validated_saved_and_in_the_structure():
    c, _ = setup()
    assert c.layers[0].autopilot == dict(action="off", after=4, unit="loops")
    ap(c, action="next", after=2, unit="bars")
    assert c.layers[0].autopilot == dict(action="next", after=2, unit="bars")
    for bad in (dict(action="sideways"), dict(after=0), dict(after=1000), dict(unit="minutes"), dict(colour=1)):
        with pytest.raises(ValueError):
            ap(c, **bad)
    opts(c, autopilot=dict(action="off"))
    assert c.slot(0, 0, 0).autopilot == dict(action="off", after=4, unit="loops")
    opts(c, autopilot=None)
    assert c.slot(0, 0, 0).autopilot is None
    assert c.state()["layers"][0]["autopilot"]["action"] == "next"
    back = md.Composition.from_json(json.loads(json.dumps(c.to_json())))
    assert back.layers[0].autopilot["unit"] == "bars"


def test_autopilot_never_runs_while_switched_off():
    c, t = setup()
    ap(c, action="next", after=1)
    t.launch_cell(0, 0, 0, "now")
    assert all(cellv == [0, 0] for _, cellv in walk(t, 0.0, 20.0))


def test_autopilot_next_after_n_loops_on_the_launch_unit_and_wraps():
    c, t = setup()
    ap(c, action="next", after=2)
    t.autopilot_on = True
    t.launch_cell(0, 0, 0, "now")
    seq = walk(t, 0.0, 26.0)
    assert first_change(seq) == (8.0, [0, 1])               # two 4 beat loops, on the bar line
    assert first_change(seq, 8.0) == (16.0, [0, 2])
    assert first_change(seq, 16.0) == (24.0, [0, 0])       # wraps to the first filled cell


def test_autopilot_prev_first_random_and_bars():
    c, t = setup()
    ap(c, action="prev", after=1)
    t.autopilot_on = True
    t.launch_cell(0, 0, 0, "now")
    assert first_change(walk(t, 0.0, 6.0)) == (4.0, [0, 2])
    c2, t2 = setup()
    ap(c2, action="first", after=1)
    t2.autopilot_on = True
    t2.launch_cell(0, 0, 2, "now")
    assert first_change(walk(t2, 0.0, 6.0)) == (4.0, [0, 0])
    c3, t3 = setup()
    ap(c3, action="random", after=3, unit="bars")
    t3.autopilot_on = True
    t3.launch_cell(0, 0, 1, "now")
    b, cellv = first_change(walk(t3, 0.0, 14.0))
    assert b == 12.0 and cellv in ([0, 0], [0, 2])          # random picks another filled cell


def test_autopilot_waits_for_a_longer_launch_unit_and_a_clip_can_override_it():
    c, t = setup()
    ap(c, action="next", after=1)
    t.autopilot_on = True
    c.apply(dict(cmd="column_set", deck=0, column=1, launch_unit="2bars"))
    t.launch_cell(0, 0, 0, "now")
    assert first_change(walk(t, 0.0, 10.0)) == (8.0, [0, 1])   # the target column launches on 2 bars
    c2, t2 = setup()
    ap(c2, action="next", after=1)
    opts(c2, col=0, autopilot=dict(action="off"))
    t2.autopilot_on = True
    t2.launch_cell(0, 0, 0, "now")
    assert first_change(walk(t2, 0.0, 12.0)) is None
    opts(c2, col=0, autopilot=dict(action="next", after=3))
    t2.launch_cell(0, 0, 0, "now")
    assert first_change(walk(t2, 12.0, 26.0)) == (24.0, [0, 1])


def test_a_hand_launch_wins_over_the_autopilot():
    c, t = setup()
    ap(c, action="next", after=1)
    t.autopilot_on = True
    t.launch_cell(0, 0, 0, "now")
    walk(t, 0.0, 3.0)
    t.launch_cell(0, 0, 2, "bar")                            # waiting for beat 4, where the autopilot would also fire
    assert first_change(walk(t, 3.25, 6.0)) == (4.0, [0, 2])


def _ap_waiting(after=1):
    """Clip 0 plays on layer 0 with the autopilot's launch of column 1 waiting for beat 4."""
    c, t = setup()
    ap(c, action="next", after=after)
    t.autopilot_on = True
    t.launch_cell(0, 0, 0, "now")
    walk(t, 0.0, 1.0)
    assert t.state()["pending"] is not None
    return c, t


def test_autopilot_moves_on_after_cancel():
    """Review 2026-12-10, finding 3: CANCEL dropped the autopilot's launch and left the play marked as planned."""
    c, t = _ap_waiting()
    t.cancel()
    assert t.state()["pending"] is None and t._auto == {}
    change = first_change(walk(t, 1.25, 12.0))
    assert change is not None and change[1] == [0, 1] and change[0] <= 8.0


def test_autopilot_moves_on_after_a_toggle_or_gate_takes_its_launch_back():
    for style, op in (("toggle", None), ("gate", "up")):
        c, t = _ap_waiting()
        opts(c, col=1, trigger=style)
        t.launch_cell(0, 0, 1, "bar", op=op)                 # the second press / the release takes the waiting launch back
        assert t.state()["pending"] is None, style
        change = first_change(walk(t, 1.25, 12.0))
        assert change is not None and change[1] == [0, 1] and change[0] <= 8.0, style


def test_autopilot_moves_on_when_its_target_slot_was_cleared_before_the_line():
    c, t = _ap_waiting()
    c.apply(dict(cmd="slot_clear", deck=0, layer=0, column=1))
    change = first_change(walk(t, 1.25, 12.0))
    assert change is not None and change[1] == [0, 2] and change[0] <= 8.0


def test_engine_autopilot_switch_and_the_assistant_rule(tmp_path):
    from stage.engine import Engine
    eng = Engine(tmp_path / "lib", tmp_path / "state", now=lambda: 0.0)
    try:
        assert eng.live()["autopilot"] == {"on": False}
        eng.submit(dict(cmd="autopilot", on=True))
        eng.frame(1 / 60)
        assert eng.live()["autopilot"] == {"on": True} and eng.transport.autopilot_on
        eng.submit(dict(cmd="autopilot", on="yes"))
        eng.frame(1 / 60)
        assert eng.live()["errors"][-1]["cmd"] == "autopilot" and eng.transport.autopilot_on
    finally:
        eng.close()
    a = assistant()
    assert a.check_command(dict(cmd="autopilot", on=True)) == {"cmd": "autopilot", "on": True}
    assert a.asks_for_autopilot("switch the autopilot on every 8 bars") and a.asks_for_autopilot("Auto-pilot please")
    assert not a.asks_for_autopilot("make it change scenes by itself")
    assert "RULE" in a.COMMANDS["autopilot"]["what"] and "RULE" in a.build_manual()
    assert a.check_command(dict(cmd="layer_set", layer=0, autopilot=dict(action="next", after=8, unit="bars")))["autopilot"]["after"] == 8


# ================================================================ plan fields for the renderer

def test_plan_carries_layer_values_comp_fx_audio_and_gen():
    c, t = setup()
    t.launch_cell(0, 0, 0, "now")
    t.cue_cell(0, 1, 0)
    plan = t.tick(1 / 60, clk(0.0), dict(level=0.5, band3=0.25))
    lay = plan["layers"][0]
    assert lay["values"]["opacity"] == 1.0 and "key_threshold" in lay["values"]
    assert plan["comp_fx"] == [] and plan["audio"]["level"] == 0.5 and plan["audio"]["bands"][3] == 0.25
    assert len(plan["audio"]["bands"]) == 8
    assert lay["draws"][0]["gen"] == {}
    pv = plan["preview"][0]
    assert "key_soft" in pv["values"] and pv["draws"][0]["gen"] == {}


def test_engine_values_cover_comp_fx_layer_key_and_generator_controls(tmp_path):
    from stage.engine import Engine
    from stage import effects as fx
    eng = Engine(tmp_path / "lib", tmp_path / "state", now=lambda: 0.0)
    try:
        eng.submit(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=dict(id=fx.GEN_PREFIX + "solid", name="s", beats=4, frames=1, fps=30)))
        eng.submit(dict(cmd="fx_add", target="comp", type="glow"))
        eng.submit(dict(cmd="select", layer=0, cell=[0, 0, 0]))
        eng.frame(1 / 60)
        eng.frame(1 / 60)
        v = eng.live()["values"]
        assert "comp/fx/0/amount" in v and "layer/0/key_threshold" in v and "layer/0/key_soft" in v
        assert any(k.startswith("clip/0/0/0/gen/") for k in v), [e for e in eng.live()["errors"]]
    finally:
        eng.close()


# ================================================================ review round 3 (research/neon_review_stage_round3_2026-12-06.md)

def engine(tmp_path, now=None):
    from stage.engine import Engine
    return Engine(tmp_path / "lib", tmp_path / "state", now=now or (lambda: 0.0))


def test_r3_b3_blackout_is_dark_when_master_base_is_zero_but_a_driver_lights_it(tmp_path):
    eng = engine(tmp_path)
    try:
        eng.submit(dict(cmd="set", path="comp/master", value=0.0))
        eng.submit(dict(cmd="set", path="comp/macro0", value=1.0))
        eng.submit(dict(cmd="driver_add", path="comp/master", spec=dict(kind="macro", index=0, mode="add", amount=0.9)))
        plan = eng.frame(1 / 60)
        assert plan["master"] == pytest.approx(0.9)
        for op in ("on", "toggle"):
            eng.submit(dict(cmd="blackout", op=op))
            plan = eng.frame(1 / 60)
            assert eng.safety_state()["blackout"] is True and plan["master"] == 0.0
            eng.submit(dict(cmd="blackout", op="off" if op == "on" else "toggle"))
            plan = eng.frame(1 / 60)
            assert eng.safety_state()["blackout"] is False and plan["master"] == pytest.approx(0.9)   # back as it was
            assert eng.comp.bank.base("master") == 0.0
    finally:
        eng.close()


def test_r3_b3_a_dark_unlit_master_is_blacked_out_by_a_press_only_and_never_raised(tmp_path):
    eng = engine(tmp_path)
    try:
        eng.submit(dict(cmd="set", path="comp/master", value=0.0))
        eng.frame(1 / 60)
        assert eng.safety_state()["blackout"] is False      # a fader at 0 is no blackout
        for on in (True, False):                            # a press is: coloured surfaces and lights do not hang on the master
            eng.submit(dict(cmd="blackout", op="toggle"))
            assert eng.frame(1 / 60)["master"] == 0.0 and eng.safety_state()["blackout"] is on
            assert eng.comp.bank.base("master") == 0.0
    finally:
        eng.close()


def test_r3_b5_autopilot_near_the_beat_limit_never_raises():
    c, t = setup()
    ap(c, action="next", after=1, unit="bars")
    t.autopilot_on = True
    b = tp.BEAT_MAX - 2.0
    t.tick(1 / 60, clk(b), {})
    t.launch_cell(0, 0, 0, "now")
    t.tick(1 / 60, clk(b), {})
    t.tick(1 / 60, clk(b + 0.5), {})                       # raised ValueError before the fix


def test_r3_h6_bounce_direction_does_not_override_once_or_random():
    c, t = setup()
    opts(c, play="once_hold", direction="bounce")
    t.launch_cell(0, 0, 0, "now")
    pos_at(t, 0.0)
    assert draws(t.tick(1 / 60, clk(5.0), {}))[0]["frame"] == 47
    c2, t2 = setup()
    opts(c2, play="random", direction="bounce")
    t2.launch_cell(0, 0, 0, "now")
    pos_at(t2, 0.0)
    for b in (0.5, 4.5, 8.5, 12.5):                         # random: always moving forward within a beat
        p0, p1 = pos_at(t2, b), pos_at(t2, b + 0.25)
        assert (p1 - p0) % 1.0 == pytest.approx(0.0625)


class FakeLink:
    def __init__(self):
        self.reading = None

    def request(self, on, bpm=None):
        pass

    def read(self):
        return self.reading


def test_r3_h7_resume_under_link_does_not_jump_or_bump_the_epoch():
    from stage.clock import Clock
    now = [100.0]
    ck, ref = Clock(bpm=120.0, now=lambda: now[0]), Clock(bpm=120.0, now=lambda: now[0])   # ref: never paused
    link = FakeLink()
    ck.attach_link(link)
    ref.attach_link(link)
    link.reading = (120.0, 10.0)
    now[0] += 0.1
    st = ck.update(0)
    ref.update(0)
    ep = st.epoch
    for _ in range(5):
        now[0] += 0.1
        link.reading = (120.0, link.reading[1] + 0.2)
        st = ck.update(0)
        ref.update(0)
    ck.pause()
    ck.update(0)
    ref.update(0)
    ck.resume()
    now[0] += 0.1
    link.reading = (120.0, link.reading[1] + 0.2)
    st = ck.update(0)
    assert st.epoch == ep and st.beat == pytest.approx(ref.update(0).beat)
    ck.pause()
    ck.update(0)
    ck.resume()
    link.reading = None                                     # Link gone on the resume frame: no backwards jump
    before = ck.beat
    now[0] += 0.1
    st = ck.update(0)
    assert st.beat >= before


def test_r3_h8_autopilot_bars_survive_a_resync():
    c, t = setup()
    ap(c, action="next", after=2, unit="bars")
    t.autopilot_on = True
    t.launch_cell(0, 0, 0, "now")
    walk(t, 0.0, 6.0)                                      # 6 of the 8 beats played
    t.tick(1 / 60, clk(0.0, epoch=1), {})                  # resync
    seq = [(b, cellv) for b, cellv in walk(t, 0.25, 10.0)]
    assert playing(t) is not None
    assert first_change([(0.0, [0, 0])] + seq) == (4.0, [0, 1])   # 2 more beats, then on the new grid's bar line


def test_r3_h8_switching_the_autopilot_off_cancels_what_it_scheduled():
    c, t = setup()
    ap(c, action="next", after=1)
    t.autopilot_on = True
    t.launch_cell(0, 0, 0, "now")
    walk(t, 0.0, 1.0)
    assert t.state()["pending"] is not None                # scheduled for beat 4
    t.autopilot_on = False
    assert t.state()["pending"] is None
    assert first_change(walk(t, 1.25, 9.0)) is None


def test_r3_h8_autopilot_off_keeps_a_hand_launch_waiting():
    c, t = setup()
    ap(c, action="next", after=1)
    t.autopilot_on = True
    t.launch_cell(0, 1, 0, "bar")                          # another layer's hand launch
    t.launch_cell(0, 0, 0, "now")
    walk(t, 0.0, 1.0)
    t.autopilot_on = False
    assert t.state()["pending"]["cells"] == {"1": [0, 0]}


def test_r3_h9_a_single_cell_launch_does_not_pull_comp_progress_back():
    c, t = setup()
    for i in range(2):
        c.apply(dict(cmd="layer_set", layer=i, transition=dict(kind="fade", beats=4.0)))
    drive(c, "comp/master", source="comp")
    t.cue_column(0, 0)
    t.go("now")
    t.tick(1 / 60, clk(0.0), {})
    assert t.tick(1 / 60, clk(3.0), {})["master"] == pytest.approx(0.75)
    t.launch_cell(0, 0, 1, "now")
    t.tick(1 / 60, clk(3.0), {})
    assert t.tick(1 / 60, clk(3.1), {})["master"] == pytest.approx(0.775)


def test_r3_h9_a_staggered_go_keeps_every_layer_of_the_column():
    c, t = setup()
    c.apply(dict(cmd="layer_set", layer=0, transition=dict(kind="fade", beats=32.0)))
    c.apply(dict(cmd="layer_set", layer=1, transition=dict(kind="fade", beats=2.0)))
    opts(c, col=0, layer=1, launch_unit="8bars")
    drive(c, "comp/master", source="comp")
    t.tick(1 / 60, clk(5.0), {})
    t.cue_column(0, 0)
    t.go()                                                 # layer 0 on beat 8, layer 1 on beat 32
    for b in (8.0, 20.0, 32.0, 33.0):
        t.tick(1 / 60, clk(b), {})
    assert t.tick(1 / 60, clk(35.0), {})["master"] == pytest.approx(27.0 / 32.0)


def test_r3_h10_a_gate_release_keeps_another_cells_waiting_launch():
    c, t = setup()
    opts(c, trigger="gate")
    t.launch_cell(0, 0, 0, "now", op="down")
    t.tick(1 / 60, clk(0.5), {})
    t.launch_cell(0, 0, 1, "bar")
    t.launch_cell(0, 0, 0, "now", op="up")
    t.tick(1 / 60, clk(0.6), {})
    assert playing(t) is None
    t.tick(1 / 60, clk(4.05), {})
    assert playing(t) == [0, 1]


def test_r3_h16_unknown_generator_is_reported_and_the_assistant_screens_new_generators(tmp_path):
    eng = engine(tmp_path)
    try:
        eng.submit(dict(cmd="slot_from_generator", deck=0, layer=0, column=0, generator="nope"))
        eng.frame(1 / 60)
        assert "unknown generator" in eng.live()["errors"][-1]["error"]
    finally:
        eng.close()
    a = assistant()

    class Eng:
        def structure(self):
            return 1, json.dumps(dict(comp=md.Composition.new(2, 4).to_json()))
    asst = a.Assistant.__new__(a.Assistant)
    asst.engine = Eng()
    scratch = asst._scratch()
    from stage import effects as fx
    name = next(iter(fx.GENERATORS))
    ctl = fx.GENERATORS[name]["params"][0].name
    asst._screen(dict(cmd="slot_from_generator", deck=0, layer=0, column=0, generator=name), scratch)
    asst._screen(dict(cmd="set", path=f"clip/0/0/0/gen/{ctl}", value=0.5), scratch)


def test_r3_h21_nudge_rate_and_clip_rate_have_their_own_ranges():
    a = assistant()
    assert a.check_command(dict(cmd="nudge", rate=0.0))["rate"] == 0.0
    assert a.check_command(dict(cmd="nudge", rate=-0.2))["rate"] == -0.2
    with pytest.raises(a._Bad):
        a.check_command(dict(cmd="nudge", rate=5.0))
    assert a.check_command(cell(rate=5.0))["rate"] == 5.0
    with pytest.raises(a._Bad):
        a.check_command(cell(rate=0.0))


def test_r3_m4_a_held_clip_reverses_at_once_and_backward_once_starts_on_the_last_frame():
    c, t = setup()
    opts(c, play="once_hold")
    t.launch_cell(0, 0, 0, "now")
    pos_at(t, 0.0)
    pos_at(t, 10.0)
    c.apply(dict(cmd="set", path="clip/0/0/0/speed", value=-1.0))
    assert pos_at(t, 11.0) == pytest.approx(0.75)
    c2, t2 = setup()
    opts(c2, play="once_clear", direction="backward")
    t2.launch_cell(0, 0, 0, "now")
    assert draws(t2.tick(1 / 60, clk(0.0), {}))[0]["frame"] == 47


def test_r3_m4_preview_keeps_its_place_across_a_resync():
    c, t = setup()
    opts(c, play="once_hold")
    t.cue_cell(0, 0, 0)
    t.tick(1 / 60, clk(2.0), {})
    plan = t.tick(1 / 60, clk(0.0, epoch=1), {})
    assert plan["preview"][0]["draws"][0]["position"] == pytest.approx(0.5)


def test_r3_m5_go_reads_the_override_of_the_column_the_cued_clip_now_sits_in():
    c, t = setup(cells=((0, 2, "a"),))
    c.apply(dict(cmd="column_set", deck=0, column=2, launch_unit="8bars"))
    t.tick(1 / 60, clk(1.0), {})
    t.cue_cell(0, 0, 2)
    c.apply(dict(cmd="column_remove", deck=0, column=0))   # no frame in between: the cue still says column 2
    t.go()
    assert t.state()["pending"]["target"] == pytest.approx(32.0)


def test_r3_m5_launches_on_one_beat_keep_their_own_transitions():
    c, t = setup()
    t.tick(1 / 60, clk(1.0), {})
    t.launch_cell(0, 0, 0, "bar", transition=dict(kind="fade", beats=4.0))
    t.launch_cell(0, 1, 0, "bar")                          # layer 1's own transition is cut
    plan = t.tick(1 / 60, clk(4.5), {})
    assert draws(plan, 1)[0]["opacity"] == pytest.approx(1.0)
    assert draws(plan, 0)[0]["opacity"] == pytest.approx(0.125)


def test_r3_m6_a_partial_clip_autopilot_keeps_the_other_keys():
    c, _ = setup()
    opts(c, autopilot=dict(action="next", after=8, unit="bars"))
    opts(c, autopilot=dict(after=2))
    assert c.slot(0, 0, 0).autopilot == dict(action="next", after=2, unit="bars")


def test_r3_m19_timeline_jump_takes_the_new_units():
    from stage import timeline as tl
    from stage.clock import LAUNCH_UNITS
    assert tuple(tl.UNITS) == LAUNCH_UNITS


def test_r3_m19_a_spout_listing_does_not_wait_for_a_camera_probe(tmp_path):
    import threading
    import time
    eng = engine(tmp_path)
    gate, entered = threading.Event(), threading.Event()

    def lister(busy_cameras, include_cameras, camera_cache_s):
        if include_cameras:
            entered.set()
            gate.wait(5)
        return []
    eng.sources_lister = lister
    try:
        th = threading.Thread(target=eng.list_sources, kwargs=dict(cameras=True))
        th.start()
        assert entered.wait(5)
        t0 = time.monotonic()
        eng.list_sources(cameras=False)
        assert time.monotonic() - t0 < 1.0
        gate.set()
        th.join(5)
    finally:
        gate.set()
        eng.close()


def test_r3_m19_selection_never_points_at_a_removed_layer(tmp_path):
    eng = engine(tmp_path)
    try:
        eng.submit(dict(cmd="select", layer=3))
        eng.frame(1 / 60)
        eng.submit(dict(cmd="layer_remove", layer=3))
        eng.frame(1 / 60)
        assert eng.live()["selected"]["layer"] in (None, 0, 1, 2)
        eng.submit(dict(cmd="undo"))
        eng.frame(1 / 60)
        assert eng.live()["selected"]["layer"] in (None, 0, 1, 2, 3)
    finally:
        eng.close()


def test_r3_m19_stop_layer_with_no_unit_uses_the_setting(tmp_path):
    eng = engine(tmp_path)
    try:
        eng.submit(dict(cmd="settings", launch_unit="2bars"))
        eng.submit(dict(cmd="stop_layer", layer=0))
        eng.frame(1 / 60)
        assert eng.live()["transport"]["pending"]["unit"] == "2bars"
    finally:
        eng.close()


def test_r3_l3_transport_and_clock_agree_on_a_boundary_a_hair_away():
    from stage.clock import Clock
    now = [0.0]
    ck = Clock(bpm=60.0, now=lambda: now[0])
    now[0] = 4.0 - 5e-7
    ck.update(0)
    _, t = setup()
    t.tick(1 / 60, clk(4.0 - 5e-7), {})
    t.launch_cell(0, 0, 0, "bar")
    assert t.state()["pending"]["target"] == pytest.approx(ck.next_boundary("bar"))


def test_r3_l3_fader_memory_forgets_removed_layers():
    c, t = setup(layers=3)
    t.tick(1 / 60, clk(0.1), {})
    gone = c.layers[2].uid
    c.apply(dict(cmd="layer_remove", layer=2))
    t.tick(1 / 60, clk(0.2), {})
    assert gone not in t._fader


def test_an_old_show_without_the_new_fields_loads_unchanged():
    old = {"format": "stage-comp", "version": 1, "deck": 0, "params": {},
           "layers": [{"name": "L1", "uid": 1, "blend": "add", "transition": {"kind": "fade", "beats": 2}}],
           "decks": [{"name": "Deck 1", "columns": 2, "slots": {"0:0": {"uid": 1, "clip": clip("x"), "sync": "half",
                                                                           "direction": "backward"}}}]}
    c = md.Composition.from_json(old)
    s = c.slot(0, 0, 0)
    assert (s.sync, s.direction, s.play) == ("half", "backward", "loop")
    assert (s.launch_unit, s.transition, s.loop_in, s.loop_out, s.rate, s.trigger, s.autopilot) == \
        (None, None, 0.0, 1.0, 1.0, "normal", None)
    l = c.layers[0]
    assert l.transition["beats"] == 2.0 and l.transition["unit"] == "beats"
    assert (l.ignore_column, l.fader_start, l.autopilot["action"]) == (False, False, "off")
    assert c.decks[0].column_opts(0) == {"launch_unit": None, "room": None}


def test_damaged_new_fields_load_as_defaults():
    raw = {"layers": [{"name": "L", "uid": 1, "ignore_column": "yes", "autopilot": {"action": "fly"}}],
           "decks": [{"name": "D", "columns": 2, "column_opts": {"0": {"launch_unit": "week"}, "x": {}, "9": {"launch_unit": "bar"}},
                      "slots": {"0:0": {"uid": 1, "clip": clip("x"), "play": "spin", "rate": 99, "loop_in": 0.9,
                                        "loop_out": 0.1, "trigger": 3, "transition": {"kind": "nope"}}}}]}
    c = md.Composition.from_json(raw)
    s = c.slot(0, 0, 0)
    assert (s.play, s.rate, s.loop_in, s.loop_out, s.trigger, s.transition) == ("loop", 1.0, 0.0, 1.0, "normal", None)
    assert c.layers[0].ignore_column is False and c.layers[0].autopilot["action"] == "off"
    assert c.state()["decks"][0]["column_opts"] == {}


# ================================================================ review 2026-12-10, minor findings 6 and 10

def test_a_column_launch_unit_also_times_the_layers_that_column_stops():
    c, t = setup()                                           # layer 1 has a clip in column 0 only
    t.launch_unit = "phrase"
    c.apply(dict(cmd="column_set", deck=0, column=1, launch_unit="now"))
    t.launch_cell(0, 0, 0, "now")
    t.launch_cell(0, 1, 0, "now")
    t.tick(1 / 60, clk(0.5), {})
    t.cue_column(0, 1)
    t.go()
    plan = t.tick(1 / 60, clk(0.6), {})
    assert [d["name"] for d in draws(plan, 0)] == ["b"] and draws(plan, 1) == []    # one scene change, not two
    assert t.state()["pending"] is None


def test_cueing_an_empty_cell_is_a_cued_stop_like_a_launch_of_it():
    c, t = setup()
    t.launch_cell(0, 0, 0, "now")
    t.tick(1 / 60, clk(0.5), {})
    t.cue_cell(0, 0, 3)                                      # empty
    assert t.state()["cued"] == {} and t.state()["cued_stops"] == [0]
    t.go("now")
    assert draws(t.tick(1 / 60, clk(0.6), {}), 0) == []      # as launch_cell on an empty cell: the layer is cleared
