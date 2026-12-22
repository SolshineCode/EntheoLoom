"""stage.transport: what plays on each layer, playheads on the beat clock, cueing and launching. Pure Python."""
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


def setup(cells=((0, 0, "bg"), (1, 0, "main"), (0, 1, "bg2"), (1, 1, "main2")), layers=3, cut=True):
    c = md.Composition.new(layers=layers, columns=4)
    for layer, col, name in cells:
        c.apply(dict(cmd="slot_set", deck=0, layer=layer, column=col, clip=clip(name)))
    if cut:
        for i in range(layers):
            c.apply(dict(cmd="layer_set", layer=i, transition=dict(kind="cut", beats=0)))
    t = tp.Transport(c, seed=1)
    t.tick(1 / 60, clk(0.0), {})
    return c, t


def draws(plan, layer):
    return [l for l in plan["layers"] if l["layer"] == layer][0]["draws"]


def names(plan):
    return {l["layer"]: [d["name"] for d in l["draws"]] for l in plan["layers"]}


def launch(t, column, beat=0.0, unit="now"):
    t.cue_column(0, column)
    t.go(unit)
    return t.tick(1 / 60, clk(beat), {})


# ---------------------------------------------------------------- cue and go

def test_nothing_plays_until_something_is_launched():
    _, t = setup()
    assert names(t.tick(1 / 60, clk(0.5), {})) == {0: [], 1: [], 2: []}


def test_cue_then_go_now_launches_the_column_and_empty_cells_stop_the_layer():
    c, t = setup(cells=((0, 0, "bg"), (1, 0, "main"), (2, 0, "top"), (0, 1, "bg2")))
    assert names(launch(t, 0)) == {0: ["bg"], 1: ["main"], 2: ["top"]}
    assert names(launch(t, 1, beat=1.0)) == {0: ["bg2"], 1: [], 2: []}   # a column is a whole scene: layers 1 and 2 stop


def test_cueing_alone_changes_nothing_on_the_output_but_feeds_the_preview():
    _, t = setup()
    launch(t, 0)
    t.cue_column(0, 1)
    plan = t.tick(1 / 60, clk(1.0), {})
    assert names(plan) == {0: ["bg"], 1: ["main"], 2: []}
    assert sorted(d["name"] for l in plan["preview"] for d in l["draws"]) == ["bg2", "main2"]
    assert t.state()["cued"] == {"0": [0, 1], "1": [0, 1]}


def test_go_on_the_bar_waits_for_the_bar_line_and_counts_down():
    _, t = setup()
    launch(t, 0)
    t.cue_column(0, 1)
    t.tick(1 / 60, clk(5.0), {})
    t.go("bar")
    st = t.state()
    assert st["pending"]["target"] == 8.0 and st["pending"]["beats_left"] == pytest.approx(3.0)
    assert names(t.tick(1 / 60, clk(7.9), {}))[0] == ["bg"]
    plan = t.tick(1 / 60, clk(8.1), {})
    assert names(plan)[0] == ["bg2"]
    assert draws(plan, 0)[0]["position"] == pytest.approx(0.1 / 4.0)     # it started on the line, not on the frame
    assert t.state()["pending"] is None


@pytest.mark.parametrize("unit,beat,target", [("beat", 5.3, 6.0), ("bar", 5.3, 8.0), ("4bars", 5.3, 16.0),
                                               ("phrase", 17.0, 32.0), ("bar", 8.0, 12.0)])
def test_launch_targets(unit, beat, target):
    _, t = setup()
    t.cue_column(0, 0)
    t.tick(1 / 60, clk(beat), {})
    t.go(unit)
    assert t.state()["pending"]["target"] == pytest.approx(target)


def test_cancel_drops_the_cue_and_the_pending_launch():
    _, t = setup()
    t.cue_column(0, 0)
    t.go("bar")
    t.cancel()
    assert t.state()["pending"] is None and t.state()["cued"] == {}
    assert names(t.tick(1 / 60, clk(9.0), {}))[0] == []


def test_a_single_cell_can_be_cued_or_launched_on_its_own():
    _, t = setup()
    launch(t, 0)
    t.launch_cell(0, 1, 1, "now")
    assert names(t.tick(1 / 60, clk(1.0), {})) == {0: ["bg"], 1: ["main2"], 2: []}
    t.cue_cell(0, 0, 1)
    assert t.state()["cued"] == {"0": [0, 1]}


def test_bad_cue_arguments_raise():
    _, t = setup()
    for bad in (lambda: t.cue_column(0, 99), lambda: t.cue_column(5, 0), lambda: t.cue_cell(0, 9, 0), lambda: t.go("fortnight"),
                lambda: t.launch_cell(0, 0, True, "now"), lambda: t.stop_layer(42, "now")):
        with pytest.raises(ValueError):
            bad()


def test_a_clock_resync_retargets_a_pending_launch_and_realigns_playing_clips():
    _, t = setup()
    launch(t, 0)
    t.tick(1 / 60, clk(5.0), {})
    t.cue_column(0, 1)
    t.go("bar")                                        # target 8
    plan = t.tick(1 / 60, clk(0.0, epoch=1), {})       # RESYNC: beat jumps back to 0
    assert draws(plan, 0)[0]["position"] == pytest.approx(0.0)
    assert t.state()["pending"]["target"] == pytest.approx(4.0)
    assert names(t.tick(1 / 60, clk(4.0, epoch=1), {}))[0] == ["bg2"]


# ---------------------------------------------------------------- playheads

def test_a_tempo_synced_clip_spans_its_beats_and_loops():
    _, t = setup()
    launch(t, 0)
    pos = [draws(t.tick(1 / 60, clk(b), {}), 0)[0]["position"] for b in (1.0, 2.0, 3.5, 4.0, 5.0)]
    assert pos == pytest.approx([0.25, 0.5, 0.875, 0.0, 0.25])
    d = draws(t.tick(1 / 60, clk(6.0), {}), 0)[0]
    assert d["frame"] == 24 and d["clip_id"] == "id-bg"


def test_half_double_and_free_sync():
    c, t = setup()
    c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, sync="half"))
    c.apply(dict(cmd="slot_opts", deck=0, layer=1, column=0, sync="double"))
    launch(t, 0)
    plan = t.tick(1 / 60, clk(1.0), {})
    assert draws(plan, 0)[0]["position"] == pytest.approx(0.125) and draws(plan, 1)[0]["position"] == pytest.approx(0.5)
    c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=1, sync="free"))
    launch(t, 1, beat=1.0)
    for _ in range(30):                                # half a second of a 2 s clip, whatever the tempo says
        plan = t.tick(1 / 60, clk(50.0, bpm=174.0), {})
    assert draws(plan, 0)[0]["position"] == pytest.approx(0.25, abs=0.01)


def test_speed_scrub_and_direction():
    c, t = setup()
    c.apply(dict(cmd="set", path="clip/0/0/0/speed", value=2.0))
    c.apply(dict(cmd="set", path="clip/0/1/0/scrub", value=0.5))
    launch(t, 0)
    plan = t.tick(1 / 60, clk(1.0), {})
    assert draws(plan, 0)[0]["position"] == pytest.approx(0.5) and draws(plan, 1)[0]["position"] == pytest.approx(0.75)
    c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=1, direction="backward"))
    c.apply(dict(cmd="slot_opts", deck=0, layer=1, column=1, direction="bounce"))
    launch(t, 1, beat=1.0)
    plan = t.tick(1 / 60, clk(2.0), {})
    assert draws(plan, 0)[0]["position"] == pytest.approx(0.75) and draws(plan, 1)[0]["position"] == pytest.approx(0.25)
    plan = t.tick(1 / 60, clk(6.0), {})                # bounce: 5 beats in = 1 beat into the way back
    assert draws(plan, 1)[0]["position"] == pytest.approx(0.75)


def test_sound_can_drive_the_speed():
    c, t = setup()
    c.apply(dict(cmd="set", path="clip/0/0/0/speed", value=0.0))
    c.apply(dict(cmd="driver_add", path="clip/0/0/0/speed", spec=dict(kind="audio", source="low", mode="range",
                                                                      lo=0.5, hi=0.75, release_ms=0)))
    launch(t, 0)                                       # range 0.5..0.75 of -4..4 is speed 0..2
    plan = t.tick(1 / 60, clk(1.0), dict(low=0.0))
    assert draws(plan, 0)[0]["position"] == pytest.approx(0.0, abs=1e-6)
    plan = t.tick(1 / 60, clk(2.0), dict(low=1.0))
    assert draws(plan, 0)[0]["position"] == pytest.approx(0.5)


def test_onset_actions_move_the_playhead():
    c, t = setup()
    c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, actions=[dict(on="kick", do="jump", beats=1.0)]))
    c.apply(dict(cmd="slot_opts", deck=0, layer=1, column=0, actions=[dict(on="snare", do="restart"),
                                                                    dict(on="hat", do="reverse")]))
    launch(t, 0)
    plan = t.tick(1 / 60, clk(1.0), dict(kick=1.0, snare=0.0))
    assert draws(plan, 0)[0]["position"] == pytest.approx(0.5)          # 1 beat played + 1 beat jumped
    plan = t.tick(1 / 60, clk(1.5), dict(kick=1.0))                    # still high: the same hit, no second jump
    assert draws(plan, 0)[0]["position"] == pytest.approx(0.625)
    plan = t.tick(1 / 60, clk(2.0), dict(snare=1.0))
    assert draws(plan, 1)[0]["position"] == pytest.approx(0.0)
    t.tick(1 / 60, clk(3.0), dict(hat=1.0))
    plan = t.tick(1 / 60, clk(3.5), {})
    assert draws(plan, 1)[0]["position"] == pytest.approx(0.125)        # was at 0.25, now running backwards


def test_random_and_chance_actions_are_repeatable_and_respect_zero_chance():
    def run(seed):
        c, _ = setup()
        c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, actions=[dict(on="beat", do="random")]))
        c.apply(dict(cmd="slot_opts", deck=0, layer=1, column=0, actions=[dict(on="kick", do="restart", chance=0.0)]))
        t = tp.Transport(c, seed=seed)
        t.tick(1 / 60, clk(0.0), {})
        launch(t, 0)
        return [(draws(p, 0)[0]["position"], draws(p, 1)[0]["position"])
                for p in (t.tick(1 / 60, clk(b), dict(kick=1.0 if b == 2.5 else 0.0)) for b in (0.5, 1.1, 2.5, 3.2))]
    a = run(3)
    assert a == run(3) and a != run(4)
    assert [p[1] for p in a] == pytest.approx([0.125, 0.275, 0.625, 0.8])   # the zero-chance restart never fires
    assert a[1][0] != pytest.approx(0.275)                                   # the beat-random jump did


# ---------------------------------------------------------------- mixing

def test_fade_transition_overlaps_the_old_and_new_clip():
    c, t = setup(cut=False)
    c.apply(dict(cmd="layer_set", layer=0, transition=dict(kind="fade", beats=2.0)))
    launch(t, 0)
    t.tick(1 / 60, clk(4.0), {})
    launch(t, 1, beat=4.0)
    ds = draws(t.tick(1 / 60, clk(5.0), {}), 0)
    assert [d["name"] for d in ds] == ["bg", "bg2"]                          # outgoing under incoming
    assert ds[0]["opacity"] == pytest.approx(0.5) and ds[1]["opacity"] == pytest.approx(0.5)
    ds = draws(t.tick(1 / 60, clk(6.1), {}), 0)
    assert [d["name"] for d in ds] == ["bg2"] and ds[0]["opacity"] == pytest.approx(1.0)


def test_stopping_a_layer_fades_it_out_or_cuts():
    c, t = setup(cut=False)
    c.apply(dict(cmd="layer_set", layer=0, transition=dict(kind="fade", beats=1.0)))
    c.apply(dict(cmd="layer_set", layer=1, transition=dict(kind="cut", beats=0)))
    launch(t, 0)
    t.stop_layer(0, "now")
    t.stop_layer(1, "now")
    plan = t.tick(1 / 60, clk(0.5), {})
    assert draws(plan, 0)[0]["opacity"] == pytest.approx(0.5) and draws(plan, 1) == []
    assert draws(t.tick(1 / 60, clk(1.1), {}), 0) == []


def test_layer_opacity_bypass_solo_crossfader_and_master():
    c, t = setup()
    c.apply(dict(cmd="set", path="layer/0/opacity", value=0.5))
    c.apply(dict(cmd="set", path="clip/0/0/0/opacity", value=0.5))
    c.apply(dict(cmd="set", path="comp/master", value=0.8))
    c.apply(dict(cmd="layer_set", layer=0, side="a"))
    c.apply(dict(cmd="layer_set", layer=1, side="b"))
    launch(t, 0)
    plan = t.tick(1 / 60, clk(1.0), {})
    by = {l["layer"]: l for l in plan["layers"]}
    assert plan["master"] == pytest.approx(0.8)
    assert by[0]["opacity"] == pytest.approx(0.5) and by[0]["draws"][0]["opacity"] == pytest.approx(0.5)
    assert by[1]["opacity"] == pytest.approx(0.0)                            # crossfader fully on A
    c.apply(dict(cmd="set", path="comp/crossfade", value=0.5))
    by = {l["layer"]: l for l in t.tick(1 / 60, clk(1.1), {})["layers"]}
    assert by[0]["opacity"] == pytest.approx(0.5) and by[1]["opacity"] == pytest.approx(1.0)   # both full in the middle
    c.apply(dict(cmd="layer_set", layer=1, solo=True))
    by = {l["layer"]: l for l in t.tick(1 / 60, clk(1.2), {})["layers"]}
    assert by[0]["opacity"] == 0.0 and by[1]["opacity"] == pytest.approx(1.0)
    c.apply(dict(cmd="layer_set", layer=1, bypass=True))
    assert {l["layer"]: l for l in t.tick(1 / 60, clk(1.3), {})["layers"]}[1]["opacity"] == 0.0


def test_the_plan_carries_effects_selections_and_driven_values():
    c, t = setup()
    c.apply(dict(cmd="fx_add", target="clip/0/0/0", type="glow"))
    c.apply(dict(cmd="fx_select", target="clip/0/0/0", index=0, kind="luma"))
    c.apply(dict(cmd="driver_add", path="clip/0/0/0/fx/0/amount", spec=dict(kind="trigger", source="kick", mode="range")))
    c.apply(dict(cmd="fx_add", target="layer/0", type="kaleidoscope"))
    c.apply(dict(cmd="fx_add", target="layer/0", type="hue"))
    c.apply(dict(cmd="fx_set", target="layer/0", index=1, enabled=False))
    c.apply(dict(cmd="layer_select", layer=0, kind="luma"))
    launch(t, 0)
    lay = [l for l in t.tick(1 / 60, clk(1.0), dict(kick=1.0))["layers"] if l["layer"] == 0][0]
    assert lay["blend"] == "add" and lay["selection"]["kind"] == "luma" and "lo" in lay["selection"]["values"]
    assert [e["type"] for e in lay["effects"]] == ["kaleidoscope"]          # the disabled one is left out
    fx = lay["draws"][0]["effects"][0]
    assert fx["type"] == "glow" and fx["values"]["amount"] == pytest.approx(1.0) and fx["selection"]["kind"] == "luma"
    assert set(lay["draws"][0]["values"]) >= {"scale", "x", "y", "rotate"}
    json.dumps(lay)


# ---------------------------------------------------------------- staying correct while the grid is edited

def test_clearing_or_replacing_a_playing_slot():
    c, t = setup()
    launch(t, 0)
    c.apply(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=clip("swapped")))
    plan = t.tick(1 / 60, clk(1.0), {})
    assert draws(plan, 0)[0]["name"] == "swapped" and draws(plan, 0)[0]["position"] == pytest.approx(0.25)
    c.apply(dict(cmd="slot_clear", deck=0, layer=1, column=0))
    assert draws(t.tick(1 / 60, clk(1.1), {}), 1) == []


def test_moving_or_removing_layers_keeps_the_right_clips_playing():
    c, t = setup()
    launch(t, 0)
    c.apply(dict(cmd="layer_move", layer=0, to=2))                           # bg's layer is now index 2
    assert names(t.tick(1 / 60, clk(1.0), {})) == {0: ["main"], 1: [], 2: ["bg"]}
    c.apply(dict(cmd="layer_remove", layer=0))
    assert names(t.tick(1 / 60, clk(1.1), {})) == {0: [], 1: ["bg"]}


def test_undo_does_not_disturb_what_is_playing():
    c, t = setup()
    launch(t, 0)
    t.tick(1 / 60, clk(1.0), {})
    c.apply(dict(cmd="set", path="layer/2/opacity", value=0.3))
    c.undo()
    plan = t.tick(1 / 60, clk(2.0), {})
    assert names(plan)[0] == ["bg"] and draws(plan, 0)[0]["position"] == pytest.approx(0.5)


@pytest.mark.parametrize("clock", [None, {}, dict(beat="x"), dict(beat=float("nan"), bpm=0), dict(beat=-3.0, bpm=-1.0, epoch="e")])
def test_tick_never_raises_on_a_bad_clock_or_signals(clock):
    _, t = setup()
    launch(t, 0)
    for sig in (None, {}, dict(kick="x", low=float("inf"))):
        plan = t.tick(float("nan"), clock, sig)
        assert isinstance(plan["layers"], list)
        json.dumps(plan)


def test_state_is_json_safe_and_shows_what_plays():
    _, t = setup()
    launch(t, 0)
    t.cue_column(0, 1)
    t.go("bar")
    st = json.loads(json.dumps(t.state()))
    assert st["playing"]["0"]["cell"] == [0, 0] and 0.0 <= st["playing"]["0"]["position"] <= 1.0
    assert st["pending"]["unit"] == "bar" and st["live_column"] == [0, 0]


# ---------------------------------------------------------------- transitions that open from the centre

def test_iris_opens_the_new_clip_from_the_centre_over_the_old_one():
    c, t = setup(cut=False)
    c.apply(dict(cmd="layer_set", layer=0, transition=dict(kind="iris", beats=2.0, x=0.2, y=-0.1)))
    launch(t, 0)
    first = draws(t.tick(1 / 60, clk(1.0), {}), 0)
    assert [d["name"] for d in first] == ["bg"] and first[0]["reveal"]["progress"] == pytest.approx(0.5)   # opens from black
    t.tick(1 / 60, clk(4.0), {})
    launch(t, 1, beat=4.0)
    old, new = draws(t.tick(1 / 60, clk(5.0), {}), 0)
    assert (old["name"], new["name"]) == ("bg", "bg2")
    assert old["opacity"] == pytest.approx(1.0) and old["reveal"] is None    # the old picture stays whole underneath
    assert new["opacity"] == pytest.approx(1.0)                              # the opening is at full strength
    r = new["reveal"]
    assert r["progress"] == pytest.approx(0.5) and (r["x"], r["y"]) == (0.2, -0.1) and r["soft"] < 0.2
    done = draws(t.tick(1 / 60, clk(6.1), {}), 0)
    assert [d["name"] for d in done] == ["bg2"] and done[0]["reveal"] is None


def test_aperture_is_a_soft_opening_that_also_fades_in():
    c, t = setup(cut=False)
    c.apply(dict(cmd="layer_set", layer=0, transition=dict(kind="aperture", beats=4.0)))
    launch(t, 0)
    t.tick(1 / 60, clk(4.0), {})
    launch(t, 1, beat=4.0)
    old, new = draws(t.tick(1 / 60, clk(5.0), {}), 0)
    assert new["reveal"]["soft"] > 0.2 and new["reveal"]["progress"] == pytest.approx(0.25)
    # the fade travels inside the reveal (the opening itself fades in); multiplying the draw's opacity instead
    # made the renderer cut a dark hole into the old picture
    assert new["reveal"]["fade"] == pytest.approx(0.25) and new["opacity"] == pytest.approx(1.0)
    assert old["opacity"] == pytest.approx(1.0)


def test_a_transition_given_with_go_overrides_the_layers_own():
    c, t = setup()                                                           # every layer is set to cut
    launch(t, 0)
    t.cue_column(0, 1)
    t.go("now", transition=dict(kind="iris", beats=2.0))
    t.tick(1 / 60, clk(0.0), {})
    plan = t.tick(1 / 60, clk(1.0), {})
    assert [len(draws(plan, i)) for i in (0, 1)] == [2, 2]
    assert draws(plan, 1)[1]["reveal"]["progress"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        t.go("now", transition=dict(kind="sparkle", beats=1))


def test_stopping_with_an_iris_closes_it_back_to_the_centre():
    c, t = setup(cut=False)
    c.apply(dict(cmd="layer_set", layer=0, transition=dict(kind="iris", beats=2.0)))
    launch(t, 0)
    t.tick(1 / 60, clk(4.0), {})
    t.stop_layer(0, "now")
    t.tick(1 / 60, clk(4.0), {})
    d = draws(t.tick(1 / 60, clk(5.0), {}), 0)[0]
    assert d["reveal"]["progress"] == pytest.approx(0.5) and d["opacity"] == pytest.approx(1.0)
    assert draws(t.tick(1 / 60, clk(6.1), {}), 0) == []


def test_dive_flies_into_the_old_clip_while_the_new_one_opens_and_morph_bends_between_them():
    c, t = setup(cut=False)
    c.apply(dict(cmd="layer_set", layer=0, transition=dict(kind="dive", beats=2.0, x=0.1)))
    c.apply(dict(cmd="layer_set", layer=1, transition=dict(kind="morph", beats=2.0)))
    launch(t, 0)
    t.tick(1 / 60, clk(4.0), {})
    launch(t, 1, beat=4.0)
    plan = t.tick(1 / 60, clk(5.0), {})
    old, new = draws(plan, 0)
    assert old["reveal"]["kind"] == "dive_out" and old["reveal"]["progress"] == pytest.approx(0.5) and old["opacity"] == 1.0
    assert new["reveal"]["kind"] == "dive" and new["reveal"]["x"] == 0.1 and new["opacity"] == 1.0
    old, new = draws(plan, 1)
    assert old["reveal"] is None and new["reveal"]["kind"] == "morph" and new["reveal"]["progress"] == pytest.approx(0.5)
    assert [len(draws(t.tick(1 / 60, clk(6.1), {}), i)) for i in (0, 1)] == [1, 1]


def test_flight_effects_exist_and_their_controls_can_be_steered_or_driven():
    from stage import effects as fx
    assert {"fly_tunnel", "fly_plane", "fly_sphere", "fly_into"} <= set(fx.EFFECTS)
    c, t = setup()
    c.apply(dict(cmd="fx_add", target="clip/0/0/0", type="fly_tunnel"))
    c.apply(dict(cmd="set", path="clip/0/0/0/fx/0/turn_x", value=0.4))                      # a hand on a stick
    c.apply(dict(cmd="driver_add", path="clip/0/0/0/fx/0/travel", spec=dict(kind="audio", source="low", mode="add",
                                                                           amount=0.25, release_ms=0)))
    launch(t, 0)
    v = draws(t.tick(1 / 60, clk(1.0), dict(low=1.0)), 0)[0]["effects"][0]["values"]
    assert v["turn_x"] == pytest.approx(0.4) and v["travel"] == pytest.approx(0.5 + 0.25 * 8.0)   # bass pushes the flight


def test_actions_follow_the_onset_counter_when_the_analyser_provides_one():
    c, t = setup()
    c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, actions=[dict(on="kick", do="restart")]))
    launch(t, 0)
    pos = []
    for beat, n in ((1.0, 5.0), (1.5, 5.0), (2.0, 6.0), (2.5, 7.0), (3.0, 7.0)):
        pos.append(draws(t.tick(1 / 60, clk(beat), dict(kick=0.0, kick_n=n)), 0)[0]["position"])
    assert pos == pytest.approx([0.25, 0.375, 0.0, 0.0, 0.125])   # the first reading only arms; back-to-back hits both land


# ================================================================ review 2026-12-06 (second reviewer)

def grid(cols=3, layers=2, beats=4.0, cut=True):
    """Layer 0 holds clips col0..col{cols-1}; layer 1 holds side0..."""
    c = md.Composition.new(layers=layers, columns=6)
    for k in range(cols):
        c.apply(dict(cmd="slot_set", deck=0, layer=0, column=k, clip=clip(f"col{k}", beats=beats)))
    if cut:
        for i in range(layers):
            c.apply(dict(cmd="layer_set", layer=i, transition=dict(kind="cut", beats=0)))
    t = tp.Transport(c, seed=1)
    t.tick(1 / 60, clk(0.0), {})
    return c, t


# ---- B1: huge beats never raise

@pytest.mark.parametrize("beat", [1e307, 1.797e308, -1e307, 1e13])
def test_b1_absurd_clock_beats_never_raise_and_stay_json_safe(beat):
    c = md.Composition.new(layers=1, columns=2)
    c.apply(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=clip("tiny", beats=0.001)))
    t = tp.Transport(c)
    t.tick(1 / 60, clk(0.0), {})
    t.cue_column(0, 0)
    t.go("phrase")
    t.launch_cell(0, 0, 0, "now")
    plan = t.tick(1 / 60, clk(beat), {})
    plan = t.tick(1 / 60, clk(beat), {})
    json.dumps(plan, allow_nan=False)
    json.dumps(t.state(), allow_nan=False)


# ---- H1: several actions on one trigger all fire

def test_h1_two_actions_on_the_same_trigger_both_fire():
    c, t = grid()
    c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0,
                 actions=[dict(on="kick", do="jump", beats=1.0), dict(on="kick", do="reverse")]))
    launch(t, 0)
    t.tick(1 / 60, clk(0.1), dict(kick_n=0.0))
    plan = t.tick(1 / 60, clk(0.2), dict(kick_n=1.0))
    assert draws(plan, 0)[0]["position"] == pytest.approx((0.1 + 1.0 + 0.1) / 4.0)       # jumped
    plan = t.tick(1 / 60, clk(0.3), dict(kick_n=1.0))
    assert draws(plan, 0)[0]["position"] == pytest.approx((1.2 - 0.1) / 4.0)             # and now runs backwards


def test_h1_two_actions_on_a_pulse_trigger_both_fire_and_the_launch_frame_only_arms():
    c, t = grid()
    c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0,
                 actions=[dict(on="hat", do="jump", beats=1.0), dict(on="hat", do="reverse")]))
    t.cue_column(0, 0)
    t.go("now")
    t.tick(1 / 60, clk(0.0), dict(hat=1.0))             # the launch frame, signal already high: arms, does not fire
    assert draws(t.tick(1 / 60, clk(0.1), dict(hat=1.0)), 0)[0]["position"] == pytest.approx(0.1 / 4.0)
    t.tick(1 / 60, clk(0.2), dict(hat=0.0))
    plan = t.tick(1 / 60, clk(0.3), dict(hat=1.0))
    assert draws(plan, 0)[0]["position"] == pytest.approx((0.3 + 1.0) / 4.0)
    plan = t.tick(1 / 60, clk(0.4), dict(hat=1.0))
    assert draws(plan, 0)[0]["position"] == pytest.approx((1.3 - 0.1) / 4.0)


# ---- H2: bounce turnaround

def test_h2_bounce_at_the_exact_turnaround_stays_on_the_last_frame():
    c, t = grid()
    c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, direction="bounce"))
    launch(t, 0)
    assert draws(t.tick(1 / 60, clk(3.95), {}), 0)[0]["frame"] == 47
    assert draws(t.tick(1 / 60, clk(4.0), {}), 0)[0]["frame"] == 47
    assert draws(t.tick(1 / 60, clk(4.05), {}), 0)[0]["frame"] == 47
    assert draws(t.tick(1 / 60, clk(8.0), {}), 0)[0]["frame"] == 0


# ---- H3: several pending launches

def two_layer_grid():
    c = md.Composition.new(layers=2, columns=4)
    for l in (0, 1):
        for k in (0, 1):
            c.apply(dict(cmd="slot_set", deck=0, layer=l, column=k, clip=clip(f"L{l}c{k}")))
        c.apply(dict(cmd="layer_set", layer=l, transition=dict(kind="cut", beats=0)))
    t = tp.Transport(c, seed=1)
    t.tick(1 / 60, clk(0.0), {})
    return c, t


def test_h3_a_now_launch_on_another_layer_does_not_pull_a_cued_bar_launch_forward():
    c, t = two_layer_grid()
    t.tick(1 / 60, clk(1.0), {})
    t.cue_column(0, 0)
    t.go("bar")                                              # both layers, target 4
    t.tick(1 / 60, clk(1.1), {})
    t.launch_cell(0, 1, 1, "now")                            # layer 1 only, this frame
    st = t.state()
    assert st["pending"]["target"] == pytest.approx(1.1)     # the earliest
    assert len(st["pending_all"]) == 2
    assert names(t.tick(1 / 60, clk(1.1), {})) == {0: [], 1: ["L1c1"]}
    assert t.state()["pending"]["target"] == pytest.approx(4.0)
    assert t.state()["pending"]["cells"] == {"0": [0, 0]}    # layer 1's entry moved to the later launch
    assert names(t.tick(1 / 60, clk(3.9), {})) == {0: [], 1: ["L1c1"]}
    assert names(t.tick(1 / 60, clk(4.0), {})) == {0: ["L0c0"], 1: ["L1c1"]}
    assert t.state()["pending"] is None and t.state()["pending_all"] == []


def test_h3_a_phrase_launch_does_not_ride_a_pending_beat_launch():
    c, t = two_layer_grid()
    t.tick(1 / 60, clk(0.5), {})
    t.launch_cell(0, 0, 0, "beat")                           # target 1
    t.launch_cell(0, 1, 0, "phrase")                         # target 16
    assert names(t.tick(1 / 60, clk(1.0), {})) == {0: ["L0c0"], 1: []}
    assert names(t.tick(1 / 60, clk(15.9), {})) == {0: ["L0c0"], 1: []}
    assert names(t.tick(1 / 60, clk(16.0), {})) == {0: ["L0c0"], 1: ["L1c0"]}


def test_h3_launches_with_the_same_target_join_and_a_later_launch_for_a_layer_wins():
    c, t = two_layer_grid()
    t.tick(1 / 60, clk(0.5), {})
    t.launch_cell(0, 0, 0, "bar")
    t.launch_cell(0, 1, 0, "bar")
    assert len(t.state()["pending_all"]) == 1 and set(t.state()["pending"]["cells"]) == {"0", "1"}
    t.launch_cell(0, 0, 1, "beat")                           # layer 0 again, earlier: replaces its entry in the bar launch
    assert len(t.state()["pending_all"]) == 2
    assert t.state()["pending"]["cells"] == {"0": [0, 1]}
    assert t.state()["pending_all"][1]["cells"] == {"1": [0, 0]}
    t.stop_layer(1, "beat")                                  # the stop wins over the pending launch for layer 1
    assert [p["cells"] for p in t.state()["pending_all"]] == [{"0": [0, 1], "1": None}]


def test_h3_cancel_drops_every_pending_launch():
    c, t = two_layer_grid()
    t.launch_cell(0, 0, 0, "bar")
    t.launch_cell(0, 1, 0, "phrase")
    t.cancel()
    assert t.state()["pending"] is None and t.state()["pending_all"] == []


def test_h3_a_resync_retargets_every_pending_launch():
    c, t = two_layer_grid()
    t.tick(1 / 60, clk(5.0), {})
    t.launch_cell(0, 0, 0, "bar")                            # 8
    t.launch_cell(0, 1, 0, "phrase")                         # 16
    t.tick(1 / 60, clk(0.0, epoch=1), {})
    assert [p["target"] for p in t.state()["pending_all"]] == [pytest.approx(4.0), pytest.approx(16.0)]


# ---- H5: playing clips follow their slot when columns are removed

def test_h5_removing_a_column_before_the_playing_clip_does_not_swap_the_picture():
    c, t = grid()
    launch(t, 1)
    c.apply(dict(cmd="column_remove", deck=0, column=0))
    plan = t.tick(1 / 60, clk(1.0), {})
    assert [d["name"] for d in draws(plan, 0)] == ["col1"]
    assert t.state()["playing"]["0"]["cell"] == [0, 0] and t.state()["playing"]["0"]["name"] == "col1"


def test_h5_removing_the_playing_column_stops_the_play():
    c, t = grid()
    launch(t, 2)
    c.apply(dict(cmd="column_remove", deck=0, column=2))
    assert draws(t.tick(1 / 60, clk(1.0), {}), 0) == []
    assert t.state()["playing"] == {}


def test_h5_cued_and_pending_cells_follow_their_slot():
    c, t = grid()
    t.cue_column(0, 2)
    c.apply(dict(cmd="column_remove", deck=0, column=0))
    assert t.state()["cued"] == {"0": [0, 1]}
    t.go("bar")
    c.apply(dict(cmd="column_remove", deck=0, column=0))
    assert t.state()["pending"]["cells"] == {"0": [0, 0], "1": None}     # layer 1 had no clip in that column: it will stop
    assert [d["name"] for d in draws(t.tick(1 / 60, clk(4.0), {}), 0)] == ["col2"]


def test_h5_undoing_a_column_remove_keeps_the_playing_slot_playing():
    c, t = grid()
    launch(t, 1)
    c.apply(dict(cmd="column_remove", deck=0, column=0))
    t.tick(1 / 60, clk(0.5), {})
    c.undo()
    plan = t.tick(1 / 60, clk(1.0), {})
    assert [d["name"] for d in draws(plan, 0)] == ["col1"] and t.state()["playing"]["0"]["cell"] == [0, 1]


# ---- H6: macro drivers on master and crossfade

def test_h6_a_macro_driver_on_master_and_crossfade_reads_the_macro():
    c, t = grid()
    c.apply(dict(cmd="set", path="comp/macro0", value=0.8))
    c.apply(dict(cmd="driver_add", path="comp/master", spec=dict(kind="macro", index=0, mode="range")))
    c.apply(dict(cmd="driver_add", path="comp/crossfade", spec=dict(kind="macro", index=0, mode="range")))
    plan = t.tick(1 / 60, clk(0.1), {})
    assert plan["master"] == pytest.approx(0.8)
    xf = {l["layer"]: l for l in plan["layers"]}
    c.apply(dict(cmd="layer_set", layer=0, side="a"))
    plan = t.tick(1 / 60, clk(0.2), {})
    assert [l for l in plan["layers"] if l["layer"] == 0][0]["opacity"] == pytest.approx(max(0.0, min(1.0, 2.0 * 0.2)))


# ---- M1: preview

def test_m1_preview_does_not_disturb_live_driver_state():
    c, t = grid()
    c.apply(dict(cmd="fx_add", target="layer/0", type="glow"))
    c.apply(dict(cmd="driver_add", path="layer/0/fx/0/amount",
                 spec=dict(kind="trigger", source="kick", mode="range", decay_beats=0.0)))
    t.cue_column(0, 0)                                       # a cue puts layer 0 in the preview
    t.tick(1 / 60, clk(0.1), dict(kick_n=0.0))
    plan = t.tick(1 / 60, clk(0.2), dict(kick_n=1.0))
    assert plan["layers"][0]["effects"][0]["values"]["amount"] == pytest.approx(1.0)
    assert c.layers[0].effects[0].bank.meters()["amount"][0] == pytest.approx(1.0)
    assert plan["preview"][0]["effects"][0]["values"]["amount"] == pytest.approx(1.0)


def test_m1_preview_playhead_honours_free_sync_direction_speed_and_scrub():
    def pos(setup_fn, elapsed=1.0, **clipkw):
        c = md.Composition.new(layers=1, columns=2)
        c.apply(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=clip("p", **clipkw)))
        setup_fn(c)
        t = tp.Transport(c)
        t.tick(1 / 60, clk(0.0), {})
        t.cue_column(0, 0)
        return t.tick(1 / 60, clk(elapsed), {})["preview"][0]["draws"][0]["position"]
    nop = lambda c: None
    assert pos(nop, beats=4.0) == pytest.approx(0.25)
    # free: 2 s long at 120 bpm, 1 beat = 0.5 s
    assert pos(lambda c: c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, sync="free")), elapsed=2.0, beats=8.0) == pytest.approx(0.5)
    assert pos(lambda c: c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, direction="backward")), beats=4.0) == pytest.approx(0.75)
    assert pos(lambda c: c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, direction="bounce")), elapsed=5.0, beats=4.0) == pytest.approx(0.75)
    assert pos(lambda c: c.apply(dict(cmd="set", path="clip/0/0/0/speed", value=2.0)), beats=4.0) == pytest.approx(0.5)
    assert pos(lambda c: c.apply(dict(cmd="set", path="clip/0/0/0/scrub", value=0.5)), beats=4.0) == pytest.approx(0.75)


# ---- M2: boundaries from the clock

def test_m2_phrase_target_uses_the_same_rounding_as_the_clock():
    c, t = two_layer_grid()
    t.tick(1 / 60, clk(15.99999), {})
    t.launch_cell(0, 0, 0, "phrase")
    assert t.state()["pending"]["target"] == pytest.approx(16.0)


def test_m2_bar_and_phrase_lengths_come_from_the_clock():
    c, t = two_layer_grid()
    t.tick(1 / 60, dict(beat=1.0, bpm=120.0, epoch=0, beats_per_bar=3, phrase_beats=12), {})
    t.launch_cell(0, 0, 0, "bar")
    t.launch_cell(0, 1, 0, "phrase")
    t.launch_cell(0, 1, 1, "4bars")
    tg = sorted(p["target"] for p in t.state()["pending_all"])
    assert tg == [pytest.approx(3.0), pytest.approx(12.0)]        # the 4bars launch joined the phrase launch (same target)
    t.cancel()
    t.launch_cell(0, 0, 0, "4bars")
    assert t.state()["pending"]["target"] == pytest.approx(12.0)


def test_m2_the_bar_action_fires_on_the_clocks_bar_length():
    c, t = grid()
    c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, actions=[dict(on="bar", do="jump", beats=1.0)]))
    t.tick(1 / 60, dict(beat=0.0, bpm=120.0, epoch=0, beats_per_bar=3), {})
    t.cue_column(0, 0)
    t.go("now")
    t.tick(1 / 60, dict(beat=0.0, bpm=120.0, epoch=0, beats_per_bar=3), {})
    t.tick(1 / 60, dict(beat=2.9, bpm=120.0, epoch=0, beats_per_bar=3), {})
    plan = t.tick(1 / 60, dict(beat=3.0, bpm=120.0, epoch=0, beats_per_bar=3), {})
    assert draws(plan, 0)[0]["position"] == pytest.approx(0.0)    # 3.0 played + the 1 beat jump = one whole loop


# ---- M3: small backward jitter is not a jump

def test_m3_small_backward_jitter_with_the_same_epoch_is_not_a_discontinuity():
    c, t = grid()
    c.apply(dict(cmd="set", path="clip/0/0/0/speed", value=2.0))
    launch(t, 0)
    t.tick(1 / 60, clk(0.5), {})
    before = draws(t.tick(1 / 60, clk(1.0), {}), 0)[0]["position"]
    after = draws(t.tick(1 / 60, clk(0.99), {}), 0)[0]["position"]          # jitter back by 0.01
    assert after == pytest.approx(before)                                    # held, not re-phased to beat 0.99
    t.launch_cell(0, 0, 1, "bar")
    target = t.state()["pending"]["target"]
    t.tick(1 / 60, clk(0.98), {})
    assert t.state()["pending"]["target"] == target


def test_m3_a_big_backward_step_or_an_epoch_change_still_realigns():
    c, t = grid()
    launch(t, 0)
    t.tick(1 / 60, clk(5.0), {})
    assert draws(t.tick(1 / 60, clk(2.0), {}), 0)[0]["position"] == pytest.approx(0.5)
    assert draws(t.tick(1 / 60, clk(1.0, epoch=7), {}), 0)[0]["position"] == pytest.approx(0.25)


# ---------------------------------------------------------------- motion phase (floaters)

def motion_setup(kind="pass", **controls):
    c, t = setup()
    c.apply(dict(cmd="slot_motion", deck=0, layer=1, column=0, kind=kind))
    for k, v in controls.items():
        c.apply(dict(cmd="set", path=f"clip/0/1/0/motion/{k}", value=v))
    return c, t


def mdraw(plan, layer=1):
    return draws(plan, layer)[0]["motion"]


def test_a_clip_without_motion_carries_kind_none_in_every_draw():
    c, t = setup()
    plan = launch(t, 0)
    assert mdraw(plan, 1) == dict(kind="none", values={}, phase=0.0)
    plan = t.tick(1 / 60, clk(2.0), {})
    assert mdraw(plan, 1)["phase"] == 0.0
    c.apply(dict(cmd="slot_set", deck=0, layer=1, column=1, clip=clip("x")))
    t.cue_column(0, 1)
    assert t.tick(1 / 60, clk(2.5), {})["preview"][1]["draws"][0]["motion"]["kind"] == "none"


def test_motion_phase_advances_with_the_beat_one_unit_per_four_beats_at_speed_one():
    c, t = motion_setup("pass")
    plan = launch(t, 0, beat=0.0)
    m = mdraw(plan)
    assert m["kind"] == "pass" and m["phase"] == 0.0
    assert set(m["values"]) == {p.name for p in __import__("stage.effects", fromlist=["x"]).MOTIONS["pass"]["params"]}
    assert mdraw(t.tick(1 / 60, clk(1.0), {}))["phase"] == pytest.approx(0.25)
    assert mdraw(t.tick(1 / 60, clk(4.0), {}))["phase"] == pytest.approx(1.0)
    c.apply(dict(cmd="set", path="clip/0/1/0/motion/speed", value=2.0))
    assert mdraw(t.tick(1 / 60, clk(5.0), {}))["phase"] == pytest.approx(1.5)
    c.apply(dict(cmd="set", path="clip/0/1/0/motion/speed", value=-1.0))
    assert mdraw(t.tick(1 / 60, clk(6.0), {}))["phase"] == pytest.approx(1.25)       # runs backwards
    assert mdraw(t.tick(1 / 60, clk(6.0), {}))["phase"] == pytest.approx(1.25)       # a stopped clock stops it


def test_motion_phase_stays_in_range_and_wraps_by_a_whole_number_of_cycles():
    c, t = motion_setup("pass", speed=8.0)
    launch(t, 0, beat=0.0)
    prev, beat, total = 0.0, 0.0, 0.0
    for _ in range(12):
        beat += 60.0
        ph = mdraw(t.tick(1 / 60, clk(beat), {}))["phase"]
        total += 60.0 * 8.0 / 4.0
        assert 0.0 <= ph < tp.MOTION_PERIOD
        d = (ph - total) % tp.MOTION_PERIOD
        assert min(d, tp.MOTION_PERIOD - d) == pytest.approx(0.0, abs=1e-6)
    assert total > tp.MOTION_PERIOD and tp.MOTION_PERIOD == int(tp.MOTION_PERIOD)
    c.apply(dict(cmd="set", path="clip/0/1/0/motion/speed", value=-8.0))
    assert 0.0 <= mdraw(t.tick(1 / 60, clk(beat + 4.0), {}))["phase"] < tp.MOTION_PERIOD


def test_a_sound_driven_speed_moves_the_phase_faster():
    c, t = motion_setup("pass", speed=0.0)
    c.apply(dict(cmd="driver_add", path="clip/0/1/0/motion/speed", spec=dict(kind="audio", source="low", mode="add", amount=0.0625, release_ms=0)))
    launch(t, 0, beat=0.0)
    quiet = mdraw(t.tick(1 / 60, clk(4.0), {"low": 0.0}))
    assert quiet["phase"] == pytest.approx(0.0)
    loud = mdraw(t.tick(1 / 60, clk(8.0), {"low": 1.0}))
    assert loud["values"]["speed"] == pytest.approx(1.0)                              # 0.0625 of the -8..8 range
    assert loud["phase"] == pytest.approx(1.0)


def test_motion_is_frozen_on_the_launch_frame_except_for_the_time_since_the_line():
    c, t = motion_setup("pass")
    t.cue_column(0, 0)
    t.go("bar")
    t.tick(1 / 60, clk(3.9), {})
    plan = t.tick(1 / 60, clk(4.5), {})                       # the frame lands half a beat past the bar line
    assert mdraw(plan, 1)["phase"] == pytest.approx(0.5 / 4.0)
    plan = t.tick(1 / 60, clk(5.5), {})
    assert mdraw(plan, 1)["phase"] == pytest.approx(1.5 / 4.0)


def test_relaunching_a_cell_starts_its_motion_again_and_stays_continuous_after():
    c, t = motion_setup("pass")
    launch(t, 0, beat=0.0)
    assert mdraw(t.tick(1 / 60, clk(2.0), {}))["phase"] == pytest.approx(0.5)
    plan = launch(t, 0, beat=2.0)                              # the same slot again
    assert mdraw(plan, 1)["phase"] == pytest.approx(0.0)
    assert mdraw(t.tick(1 / 60, clk(3.0), {}))["phase"] == pytest.approx(0.25)


def test_a_clock_resync_realigns_the_phase_with_the_clock_like_a_playhead():
    c, t = motion_setup("pass")
    launch(t, 0, beat=0.0)
    t.tick(1 / 60, clk(2.0), {})
    plan = t.tick(1 / 60, clk(8.0, epoch=1), {})              # resync: a new epoch, the beat number jumps
    assert mdraw(plan, 1)["phase"] == pytest.approx(8.0 / 4.0)
    assert mdraw(t.tick(1 / 60, clk(9.0, epoch=1), {}))["phase"] == pytest.approx(9.0 / 4.0)
    plan = t.tick(1 / 60, clk(1.0, epoch=2), {})              # and back down
    assert mdraw(plan, 1)["phase"] == pytest.approx(0.25)
    assert mdraw(t.tick(1 / 60, clk(1.5, epoch=2), {}))["phase"] == pytest.approx(0.375)


def test_the_preview_carries_the_cued_motion_without_touching_the_live_phase():
    c, t = motion_setup("approach", speed=2.0)
    t.tick(1 / 60, clk(0.0), {})
    t.cue_column(0, 0)
    p1 = t.tick(1 / 60, clk(1.0), {})
    layers = [l["layer"] for l in p1["preview"]]
    assert 1 in layers and layers == sorted(layers)            # review L1: a real check, not "None or equal"
    prev = {l["layer"]: l for l in p1["preview"]}[1]["draws"][0]["motion"]
    assert prev["kind"] == "approach" and prev["phase"] == pytest.approx(1.0 * 2.0 / 4.0)
    assert prev["values"]["speed"] == 2.0
    assert names(p1)[1] == []                                  # nothing live yet
    t.go("now")
    live = mdraw(t.tick(1 / 60, clk(1.0), {}), 1)
    assert live["phase"] == pytest.approx(0.0)                 # the preview's phase never became the live one


def test_the_preview_motion_reads_driven_values_by_peek():
    c, t = motion_setup("pass", speed=0.0)
    c.apply(dict(cmd="driver_add", path="clip/0/1/0/motion/size", spec=dict(kind="audio", source="low", mode="add", amount=0.5, release_ms=0)))
    launch(t, 0, beat=0.0)
    t.tick(1 / 60, clk(1.0), {"low": 1.0})
    t.cue_column(0, 0)
    plan = t.tick(1 / 60, clk(2.0), {"low": 1.0})
    live = mdraw(plan, 1)["values"]["size"]
    pv = {l["layer"]: l for l in plan["preview"]}[1]["draws"][0]["motion"]["values"]["size"]
    assert pv == pytest.approx(live)                           # peek reads what the live pass stepped, without stepping


# ---------------------------------------------------------------- adjust target: LIVE or NEXT

def nx(c, **cmd):
    """A command aimed at NEXT. Effect commands already use `target` for their owner path, so they say `adjust`."""
    key = "adjust" if cmd["cmd"].startswith("fx_") else "target"
    return c.apply(dict(cmd, **{key: "next"}))


def prev_layer(plan, layer):
    return next((l for l in plan["preview"] if l["layer"] == layer), None)


def playing_setup(**kw):
    c, t = setup(**kw)
    plan = launch(t, 0, beat=0.0)
    return c, t, plan


def test_a_next_layer_edit_leaves_the_live_plan_alone_and_changes_the_preview():
    c, t, _ = playing_setup()
    nx(c, cmd="set", path="layer/1/opacity", value=0.3)
    assert c.layers[1].bank.base("opacity") == 1.0
    assert c.pending_count() == 1
    plan = t.tick(1 / 60, clk(0.5), {})
    assert plan["layers"][1]["opacity"] == 1.0
    p = prev_layer(plan, 1)
    assert p is not None and p["opacity"] == pytest.approx(0.3)
    assert p["draws"][0]["name"] == "main"                          # the playing clip, dressed in the next look
    assert prev_layer(plan, 0) is None and prev_layer(plan, 2) is None   # layers without pending changes stay out


def test_go_commits_the_pending_layer_on_the_launch_frame_and_for_layers_not_launching():
    c, t, _ = playing_setup()
    nx(c, cmd="set", path="layer/0/opacity", value=0.25)           # layer 0 is not part of what is cued below
    nx(c, cmd="layer_set", layer=1, blend="screen")
    t.cue_cell(0, 1, 1)
    t.go("bar")
    plan = t.tick(1 / 60, clk(3.9), {})
    assert plan["layers"][0]["opacity"] == 1.0 and plan["layers"][1]["blend"] == "add"
    plan = t.tick(1 / 60, clk(4.0), {})
    assert plan["layers"][0]["opacity"] == 0.25 and plan["layers"][1]["blend"] == "screen"
    assert c.pending_count() == 0 and prev_layer(plan, 0) is None
    assert names(plan)[1] == ["main2"]                              # the clip changed in the same frame


def test_a_next_layer_effect_shows_only_in_the_preview_until_go():
    c, t, _ = playing_setup()
    nx(c, cmd="fx_add", target="layer/1", type="glow")
    assert c.layers[1].effects == []
    plan = t.tick(1 / 60, clk(0.5), {})
    assert plan["layers"][1]["effects"] == []
    assert [e["type"] for e in prev_layer(plan, 1)["effects"]] == ["glow"]
    nx(c, cmd="fx_set", target="layer/1", index=0, enabled=False)
    assert prev_layer(t.tick(1 / 60, clk(0.6), {}), 1)["effects"] == []
    nx(c, cmd="fx_set", target="layer/1", index=0, enabled=True)
    nx(c, cmd="set", path="layer/1/fx/0/amount", value=0.9)
    t.go("now")                                                      # nothing cued: no launch, no commit
    assert c.layers[1].effects == []
    t.cue_column(0, 1)
    t.go("now")
    plan = t.tick(1 / 60, clk(1.0), {})
    assert [e["type"] for e in plan["layers"][1]["effects"]] == ["glow"]
    assert plan["layers"][1]["effects"][0]["values"]["amount"] == 0.9


def test_a_next_edit_on_a_cued_slot_that_is_not_playing_goes_straight_to_the_slot():
    c, t, _ = playing_setup()
    t.cue_column(0, 1)
    nx(c, cmd="set", path="clip/0/1/1/opacity", value=0.4)
    nx(c, cmd="fx_add", target="clip/0/1/1", type="glow")
    nx(c, cmd="slot_opts", deck=0, layer=1, column=1, sync="half")
    s = c.slot(0, 1, 1)
    assert s.bank.base("opacity") == 0.4 and len(s.effects) == 1 and s.sync == "half"
    assert c.pending_count() == 0
    p = prev_layer(t.tick(1 / 60, clk(0.5), {}), 1)
    assert p["draws"][0]["opacity"] == pytest.approx(0.4)
    c.undo()                                                         # these were ordinary undoable edits
    c.undo()
    assert s.bank.base("opacity") == 0.4 and c.slot(0, 1, 1).sync != "half"


def test_a_next_edit_on_the_playing_slot_goes_to_its_copy_and_commits_at_go():
    c, t, _ = playing_setup()
    live_slot = c.slot(0, 1, 0)
    uid0 = live_slot.uid
    nx(c, cmd="set", path="clip/0/1/0/opacity", value=0.4)
    nx(c, cmd="fx_add", target="clip/0/1/0", type="invert")
    nx(c, cmd="slot_motion", deck=0, layer=1, column=0, kind="pass")
    nx(c, cmd="slot_opts", deck=0, layer=1, column=0, direction="backward")
    assert live_slot.bank.base("opacity") == 1.0 and live_slot.effects == [] and live_slot.motion.kind == "none"
    assert live_slot.direction == "forward"
    assert c.pending_count() == 1
    plan = t.tick(1 / 60, clk(0.5), {})
    d = draws(plan, 1)[0]
    assert d["opacity"] == 1.0 and d["effects"] == [] and d["motion"]["kind"] == "none"
    pd = prev_layer(plan, 1)["draws"][0]
    assert pd["opacity"] == pytest.approx(0.4) and [e["type"] for e in pd["effects"]] == ["invert"]
    assert pd["motion"]["kind"] == "pass"
    t.cue_cell(0, 1, 1)
    t.go("bar")
    plan = t.tick(1 / 60, clk(4.0), {})
    assert c.slot(0, 1, 0) is live_slot and live_slot.uid == uid0          # review L1: compared with the uid before
    assert live_slot.bank.base("opacity") == 0.4 and live_slot.motion.kind == "pass" and live_slot.direction == "backward"
    assert c.pending_count() == 0


def test_relaunching_the_playing_cell_previews_its_pending_copy():
    c, t, _ = playing_setup()
    nx(c, cmd="set", path="clip/0/1/0/opacity", value=0.5)
    t.cue_cell(0, 1, 0)
    plan = t.tick(1 / 60, clk(0.5), {})
    assert prev_layer(plan, 1)["draws"][0]["opacity"] == pytest.approx(0.5)
    t.go("now")
    plan = t.tick(1 / 60, clk(0.5), {})
    assert draws(plan, 1)[0]["opacity"] == pytest.approx(0.5)


def test_cancel_drops_the_cue_and_every_pending_copy():
    c, t, _ = playing_setup()
    nx(c, cmd="set", path="layer/1/opacity", value=0.3)
    nx(c, cmd="set", path="clip/0/1/0/opacity", value=0.3)
    t.cue_column(0, 1)
    assert c.pending_count() == 2 and t.state()["cued"] != {}
    t.cancel()
    assert c.pending_count() == 0 and t.state()["cued"] == {}
    plan = t.tick(1 / 60, clk(0.5), {})
    assert plan["preview"] == [] and plan["layers"][1]["opacity"] == 1.0 and c.layers[1].bank.base("opacity") == 1.0


def test_adjust_discard_drops_the_pending_copies_but_keeps_the_cue():
    c, t, _ = playing_setup()
    nx(c, cmd="set", path="layer/1/opacity", value=0.3)
    nx(c, cmd="fx_add", target="clip/0/1/0", type="glow")
    t.cue_column(0, 1)
    t.adjust_discard()
    assert c.pending_count() == 0 and t.state()["cued"] != {}
    plan = t.tick(1 / 60, clk(0.5), {})
    assert prev_layer(plan, 1)["opacity"] == 1.0 and prev_layer(plan, 1)["draws"][0]["name"] == "main2"
    t.adjust_discard()                                                   # nothing pending: harmless
    assert c.pending_count() == 0


def test_master_and_the_crossfader_ignore_the_target():
    c, t, _ = playing_setup()
    nx(c, cmd="set", path="comp/master", value=0.5)
    nx(c, cmd="set", path="comp/crossfade", value=0.5)
    nx(c, cmd="set", path="comp/macro3", value=0.7)
    nx(c, cmd="driver_add", path="comp/macro1", spec=dict(kind="lfo"))
    nx(c, cmd="deck_select", deck=0)
    assert (c.bank.base("master"), c.bank.base("crossfade"), c.bank.base("macro3")) == (0.5, 0.5, 0.7)
    assert len(c.bank.drivers("macro1")) == 1 and c.pending_count() == 0
    assert t.tick(1 / 60, clk(0.5), {})["master"] == 0.5


@pytest.mark.parametrize("cmd", [
    dict(cmd="layer_add"), dict(cmd="layer_remove", layer=2), dict(cmd="layer_move", layer=0, to=2),
    dict(cmd="column_add", deck=0), dict(cmd="column_remove", deck=0, column=3), dict(cmd="deck_add"),
    dict(cmd="slot_clear", deck=0, layer=1, column=0),                                   # the playing slot
    dict(cmd="slot_set", deck=0, layer=1, column=0, clip=clip("other")),                 # the playing slot
    dict(cmd="layer_set", layer=1, name="renamed"), dict(cmd="layer_set", layer=1, bypass=True),
    dict(cmd="layer_set", layer=1, solo=True), dict(cmd="layer_set", layer=1, side="a"),
])
def test_refused_structural_commands_leave_everything_unchanged(cmd):
    c, t, _ = playing_setup()
    before = json.dumps(c.to_json(), sort_keys=True)
    rev = c.revision
    with pytest.raises(ValueError, match="NEXT"):
        nx(c, **cmd)
    assert json.dumps(c.to_json(), sort_keys=True) == before and c.revision == rev and c.pending_count() == 0
    t.tick(1 / 60, clk(0.5), {})


def test_filling_the_grid_is_allowed_on_slots_that_are_not_playing():
    c, t, _ = playing_setup()
    nx(c, cmd="slot_set", deck=0, layer=1, column=3, clip=clip("fresh"))
    assert c.slot(0, 1, 3).name == "fresh"
    nx(c, cmd="slot_set", deck=0, layer=1, column=1, clip=clip("replaced"))
    assert c.slot(0, 1, 1).name == "replaced"
    nx(c, cmd="slot_clear", deck=0, layer=1, column=1)
    assert c.slot(0, 1, 1) is None and c.pending_count() == 0


def test_bad_next_values_are_rejected_and_leave_no_stray_copy():
    c, t, _ = playing_setup()
    with pytest.raises(ValueError):
        nx(c, cmd="set", path="layer/1/opacity", value="x")
    with pytest.raises(ValueError):
        nx(c, cmd="fx_add", target="layer/1", type="nonsense")
    with pytest.raises(ValueError):
        c.apply(dict(cmd="set", path="layer/1/opacity", value=0.5, target="sideways"))
    with pytest.raises(ValueError):
        nx(c, cmd="set", path="layer/9/opacity", value=0.5)
    assert c.pending_count() == 0


def test_pending_copies_survive_unrelated_live_edits_and_undo_and_stay_out_of_the_file():
    c, t, _ = playing_setup()
    nx(c, cmd="set", path="layer/1/opacity", value=0.3)
    nx(c, cmd="set", path="clip/0/1/0/opacity", value=0.6)
    saved = json.dumps(c.to_json(), sort_keys=True)
    c.apply(dict(cmd="set", path="layer/0/opacity", value=0.8))
    c.apply(dict(cmd="slot_set", deck=0, layer=2, column=3, clip=clip("z")))
    c.apply(dict(cmd="layer_set", layer=2, blend="screen"))
    c.undo()
    c.undo()
    c.apply(dict(cmd="layer_add"))
    c.undo()
    assert c.pending_count() == 2
    p = prev_layer(t.tick(1 / 60, clk(0.5), {}), 1)
    assert p["opacity"] == pytest.approx(0.3) and p["draws"][0]["opacity"] == pytest.approx(0.6)
    assert "pending" not in json.dumps(c.to_json()) and "next" not in json.dumps(c.state())
    again = md.Composition.from_json(json.loads(json.dumps(c.to_json())))
    assert again.pending_count() == 0
    assert json.loads(saved)["layers"][1]["params"]["opacity"]["base"] == 1.0


def test_removing_a_layer_live_drops_its_pending_copy_without_raising():
    c, t, _ = playing_setup()
    nx(c, cmd="set", path="layer/2/opacity", value=0.3)
    nx(c, cmd="set", path="layer/1/opacity", value=0.3)
    nx(c, cmd="set", path="clip/0/1/0/opacity", value=0.3)
    c.apply(dict(cmd="layer_remove", layer=1))
    plan = t.tick(1 / 60, clk(0.5), {})
    assert c.pending_count() == 1 and len(plan["layers"]) == 2
    assert prev_layer(plan, 1)["opacity"] == pytest.approx(0.3)      # the old layer 2 is layer 1 now, copy followed it
    c.apply(dict(cmd="slot_clear", deck=0, layer=0, column=0))
    t.tick(1 / 60, clk(0.6), {})
    t.cue_column(0, 1)
    t.go("now")
    t.tick(1 / 60, clk(0.7), {})


def test_a_slot_replaced_live_drops_the_stale_copy():
    c, t, _ = playing_setup()
    nx(c, cmd="set", path="clip/0/1/0/opacity", value=0.3)
    c.apply(dict(cmd="slot_set", deck=0, layer=1, column=0, clip=clip("different")))
    t.cue_cell(0, 1, 1)
    t.go("now")
    plan = t.tick(1 / 60, clk(0.5), {})
    assert c.pending_count() == 0 and c.slot(0, 1, 0).bank.base("opacity") == 1.0


def test_adjust_commit_applies_now_or_on_the_next_boundary_without_a_launch():
    c, t, _ = playing_setup()
    nx(c, cmd="set", path="layer/1/opacity", value=0.3)
    t.adjust_commit()
    assert c.layers[1].bank.base("opacity") == 0.3 and c.pending_count() == 0
    nx(c, cmd="set", path="layer/1/opacity", value=0.6)
    t.adjust_commit("bar")
    plan = t.tick(1 / 60, clk(3.5), {})
    assert plan["layers"][1]["opacity"] == pytest.approx(0.3) and c.pending_count() == 1
    plan = t.tick(1 / 60, clk(4.0), {})
    assert plan["layers"][1]["opacity"] == pytest.approx(0.6) and c.pending_count() == 0
    with pytest.raises(ValueError):
        t.adjust_commit("fortnight")


def test_cancel_drops_a_scheduled_commit_too():
    c, t, _ = playing_setup()
    nx(c, cmd="set", path="layer/1/opacity", value=0.6)
    t.adjust_commit("bar")
    t.cancel()
    nx(c, cmd="set", path="layer/1/opacity", value=0.7)
    t.tick(1 / 60, clk(4.5), {})
    assert c.layers[1].bank.base("opacity") == 1.0 and c.pending_count() == 1


def test_a_commit_keeps_unchanged_effects_and_their_driver_state():
    c, t, _ = playing_setup()
    c.apply(dict(cmd="fx_add", target="layer/1", type="glow"))
    c.apply(dict(cmd="fx_add", target="layer/1", type="hue"))
    c.apply(dict(cmd="driver_add", path="layer/1/fx/0/amount", spec=dict(kind="lfo")))
    glow, hue = c.layers[1].effects
    rt = glow.bank._rts["amount"][0]
    nx(c, cmd="set", path="layer/1/opacity", value=0.5)
    nx(c, cmd="set", path="layer/1/fx/1/amount", value=0.4)
    nx(c, cmd="fx_add", target="layer/1", type="invert")
    before = [t.tick(1 / 60, clk(0.1 * i), {})["layers"][1]["effects"][0]["values"]["amount"] for i in range(1, 4)]
    t.adjust_commit()
    after = t.tick(1 / 60, clk(0.5), {})["layers"][1]
    assert c.layers[1].effects[0] is glow and c.layers[1].effects[1] is hue and glow.bank._rts["amount"][0] is rt
    assert [e["type"] for e in after["effects"]] == ["glow", "hue", "invert"]
    assert after["effects"][1]["values"]["amount"] == pytest.approx(0.4) and after["opacity"] == 0.5
    assert abs(after["effects"][0]["values"]["amount"] - before[-1]) < 0.2        # the LFO ran on, no restart


def test_pending_effect_order_and_removal_commit_by_identity():
    c, t, _ = playing_setup()
    c.apply(dict(cmd="fx_add", target="layer/1", type="glow"))
    c.apply(dict(cmd="fx_add", target="layer/1", type="hue"))
    glow, hue = c.layers[1].effects
    nx(c, cmd="fx_move", target="layer/1", index=0, to=1)
    assert c.layers[1].effects == [glow, hue]
    nx(c, cmd="fx_remove", target="layer/1", index=0)                  # the pending order is [hue, glow]: hue goes
    t.adjust_commit()
    assert c.layers[1].effects == [glow]


def test_the_preview_of_a_pending_layer_shows_the_live_driver_outputs_of_unchanged_controls():
    c, t, _ = playing_setup()
    c.apply(dict(cmd="fx_add", target="layer/1", type="glow"))
    c.apply(dict(cmd="driver_add", path="layer/1/fx/0/amount", spec=dict(kind="audio", source="low", mode="scale", depth=1.0, release_ms=0)))
    nx(c, cmd="layer_set", layer=1, blend="screen")
    plan = t.tick(1 / 60, clk(0.5), {"low": 0.5})
    live = plan["layers"][1]["effects"][0]["values"]["amount"]
    pv = prev_layer(plan, 1)
    assert live == pytest.approx(0.25) and pv["blend"] == "screen"
    assert pv["effects"][0]["values"]["amount"] == pytest.approx(live)


# ---------------------------------------------------------------- effect layers (fx_layer)

def test_every_layer_entry_of_the_plan_carries_fx_layer_live_and_preview():
    c, t = setup()
    c.apply(dict(cmd="layer_set", layer=2, fx_layer=True))
    t.cue_cell(0, 0, 1)
    plan = t.tick(1 / 60, clk(0.1), {})
    assert [l["fx_layer"] for l in plan["layers"]] == [False, False, True]
    assert plan["preview"] and all(isinstance(l["fx_layer"], bool) for l in plan["preview"])
    c.apply(dict(cmd="layer_set", layer=0, blend="screen", adjust="next"))
    plan = t.tick(1 / 60, clk(0.2), {})
    assert any(l["layer"] == 0 for l in plan["preview"]) and all("fx_layer" in l for l in plan["preview"])
    json.dumps(plan)


def test_launch_cell_and_column_launches_skip_an_effect_layer_without_error():
    c, t = setup(cells=((0, 0, "bg"), (1, 0, "main"), (2, 0, "top")))
    c.apply(dict(cmd="layer_set", layer=1, fx_layer=True))
    t.launch_cell(0, 1, 0, "now")                                             # no error
    assert names(t.tick(1 / 60, clk(0.1), {})) == {0: [], 1: [], 2: []}
    assert names(launch(t, 0, beat=0.2)) == {0: ["bg"], 1: [], 2: ["top"]}    # a column launch skips its row


def test_cue_cell_and_cue_column_skip_an_effect_layer():
    c, t = setup(cells=((0, 0, "bg"), (1, 0, "main")))
    c.apply(dict(cmd="layer_set", layer=1, fx_layer=True))
    t.cue_cell(0, 1, 0)
    assert t.state()["cued"] == {}
    t.cue_column(0, 0)
    assert t.state()["cued"] == {"0": [0, 0]}
    t.go("now")
    assert names(t.tick(1 / 60, clk(0.1), {})) == {0: ["bg"], 1: [], 2: []}


def test_a_launch_that_was_pending_when_the_flag_went_on_is_dropped_at_its_line():
    c, t = setup()
    t.launch_cell(0, 0, 0, "bar")
    c.apply(dict(cmd="layer_set", layer=0, fx_layer=True))
    assert names(t.tick(1 / 60, clk(4.1), {}))[0] == []


def test_turning_the_flag_on_stops_a_playing_clip_through_the_layers_transition():
    c, t = setup(cut=False)
    c.apply(dict(cmd="layer_set", layer=0, transition=dict(kind="fade", beats=2.0)))
    launch(t, 0)
    t.tick(1 / 60, clk(4.0), {})
    c.apply(dict(cmd="layer_set", layer=0, fx_layer=True))
    ds = draws(t.tick(1 / 60, clk(5.0), {}), 0)                               # a fade started at 5.0: still fully there
    assert [d["name"] for d in ds] == ["bg"] and ds[0]["opacity"] == pytest.approx(1.0)
    ds = draws(t.tick(1 / 60, clk(6.0), {}), 0)
    assert [d["name"] for d in ds] == ["bg"] and ds[0]["opacity"] == pytest.approx(0.5)
    assert draws(t.tick(1 / 60, clk(7.1), {}), 0) == []
    assert t.state()["playing"].get("0") is None


def test_turning_the_flag_on_with_a_cut_transition_clears_the_layer_at_once():
    c, t = setup()
    launch(t, 0)
    c.apply(dict(cmd="layer_set", layer=0, fx_layer=True))
    assert names(t.tick(1 / 60, clk(0.5), {}))[0] == []
    assert names(t.tick(1 / 60, clk(1.0), {}))[1] == ["main"]                 # other layers are untouched


# ---------------------------------------------------------------- at= and launch_clip

def test_at_launches_on_exactly_that_beat_between_frames():
    c, t = setup()
    t.tick(1 / 60, clk(3.9), {})
    t.launch_cell(0, 0, 0, "now", at=4.0)
    assert names(t.tick(1 / 60, clk(3.95), {}))[0] == []                      # not yet
    ds = draws(t.tick(1 / 60, clk(4.05), {}), 0)                              # landed 0.05 beat past the line
    assert ds[0]["name"] == "bg" and ds[0]["position"] == pytest.approx(0.05 / 4.0)
    ds = draws(t.tick(1 / 60, clk(5.05), {}), 0)
    assert ds[0]["position"] == pytest.approx(1.05 / 4.0)


def test_at_in_the_past_fires_on_the_next_tick_with_the_playhead_offset():
    c, t = setup()
    t.tick(1 / 60, clk(2.0), {})
    t.launch_cell(0, 0, 0, "bar", at=1.5)                                     # unit is ignored when at is given
    ds = draws(t.tick(1 / 60, clk(2.1), {}), 0)
    assert ds[0]["position"] == pytest.approx(0.6 / 4.0)


def test_at_does_not_touch_the_transports_own_beat():
    c, t = setup()
    t.tick(1 / 60, clk(2.0), {})
    t.launch_cell(0, 0, 0, "now", at=1.5)
    assert t.beat == 2.0


def test_at_also_works_for_stop_layer_and_keeps_a_transition_exact():
    c, t = setup(cut=False)
    c.apply(dict(cmd="layer_set", layer=0, transition=dict(kind="fade", beats=2.0)))
    launch(t, 0)
    t.tick(1 / 60, clk(4.0), {})
    t.stop_layer(0, "now", at=4.5)
    assert draws(t.tick(1 / 60, clk(4.4), {}), 0)[0]["opacity"] == pytest.approx(1.0)
    ds = draws(t.tick(1 / 60, clk(5.5), {}), 0)                               # one beat into a 2 beat fade out
    assert ds[0]["opacity"] == pytest.approx(0.5)


@pytest.mark.parametrize("bad", ["x", float("nan"), float("inf"), True, None])
def test_a_bad_at_is_refused_unless_it_is_none(bad):
    c, t = setup()
    if bad is None:
        t.launch_cell(0, 0, 0, "now", at=None)
        return
    with pytest.raises(ValueError, match="at"):
        t.launch_cell(0, 0, 0, "now", at=bad)
    with pytest.raises(ValueError, match="at"):
        t.stop_layer(0, "now", at=bad)
    assert t.state()["pending_all"] == []


def test_at_launches_with_the_same_beat_join_one_launch():
    c, t = setup()
    t.launch_cell(0, 0, 0, "now", at=3.0)
    t.launch_cell(0, 1, 0, "now", at=3.0)
    assert len(t.state()["pending_all"]) == 1


def test_launch_clip_plays_a_clip_that_is_not_in_the_grid():
    c, t = setup()
    t.launch_clip(1, clip("loose", beats=8.0, frames=96), "now")
    plan = t.tick(1 / 60, clk(0.1), {})
    d = draws(plan, 1)[0]
    assert d["name"] == "loose" and d["clip_id"] == "id-loose" and d["frames"] == 96
    assert d["effects"] == [] and d["motion"]["kind"] == "none"
    ds = draws(t.tick(1 / 60, clk(2.1), {}), 1)
    assert ds[0]["position"] == pytest.approx(2.0 / 8.0, abs=0.02)            # 8 beats long, tempo synced
    assert t.state()["playing"]["1"]["cell"] is None


def test_launch_clip_reports_cell_null_and_its_name_in_state():
    _, t = setup()
    t.launch_clip(1, clip("loose"), "now")
    t.tick(1 / 60, clk(0.1), {})
    st = json.loads(json.dumps(t.state()))
    assert st["playing"]["1"]["cell"] is None and st["playing"]["1"]["name"] == "loose"
    t.launch_clip(0, clip("later"), "bar")
    p = json.loads(json.dumps(t.state()))["pending"]
    assert p["cells"]["0"] is not None and p["unit"] == "bar"


def test_launch_clip_with_at_and_a_transition():
    _, t = setup(cut=False)
    t.tick(1 / 60, clk(1.0), {})
    t.launch_clip(0, clip("loose"), "now", transition=dict(kind="fade", beats=2.0), at=2.0)
    assert draws(t.tick(1 / 60, clk(1.9), {}), 0) == []
    ds = draws(t.tick(1 / 60, clk(3.0), {}), 0)
    assert ds[0]["name"] == "loose" and ds[0]["opacity"] == pytest.approx(0.5)


def test_a_transient_play_survives_a_layer_move_and_is_dropped_with_a_removed_layer():
    c, t = setup()
    t.launch_clip(0, clip("loose"), "now")
    t.tick(1 / 60, clk(0.1), {})
    c.apply(dict(cmd="layer_move", layer=0, to=2))
    plan = t.tick(1 / 60, clk(1.0), {})
    assert names(plan) == {0: [], 1: [], 2: ["loose"]}
    assert t.state()["playing"]["2"]["name"] == "loose"
    c.apply(dict(cmd="layer_remove", layer=2))
    assert names(t.tick(1 / 60, clk(1.1), {})) == {0: [], 1: []}


def test_the_next_launch_or_stop_of_the_layer_ends_a_transient_play():
    c, t = setup()
    t.launch_clip(0, clip("loose"), "now")
    t.tick(1 / 60, clk(0.1), {})
    t.launch_cell(0, 0, 0, "now")
    assert names(t.tick(1 / 60, clk(0.2), {}))[0] == ["bg"]
    t.launch_clip(0, clip("loose2"), "now")
    assert names(t.tick(1 / 60, clk(0.3), {}))[0] == ["loose2"]
    t.launch_clip(0, clip("loose3"), "now")
    assert names(t.tick(1 / 60, clk(0.4), {}))[0] == ["loose3"]               # a clip replaces a clip
    t.stop_layer(0, "now")
    assert names(t.tick(1 / 60, clk(0.5), {}))[0] == []


def test_launch_clip_on_an_effect_layer_is_skipped_and_bad_input_raises():
    c, t = setup()
    c.apply(dict(cmd="layer_set", layer=2, fx_layer=True))
    t.launch_clip(2, clip("loose"), "now")
    assert names(t.tick(1 / 60, clk(0.1), {}))[2] == []
    with pytest.raises(ValueError):
        t.launch_clip(9, clip("loose"), "now")
    with pytest.raises(ValueError):
        t.launch_clip(0, dict(name="no id"), "now")
    with pytest.raises(ValueError):
        t.launch_clip(0, clip("loose"), "fortnight")
    assert t.state()["pending_all"] == []


def test_a_transient_play_does_not_count_as_a_grid_slot_for_adjust_routing():
    c, t = setup()
    t.launch_clip(0, clip("loose"), "now")
    t.tick(1 / 60, clk(0.1), {})
    c.apply(dict(cmd="set", path="clip/0/0/0/opacity", value=0.5, adjust="next"))   # the grid slot is not playing
    assert c.pending_count() == 0


def test_launching_a_cell_drops_that_layers_cue_and_keeps_the_others():
    # the panel cues on the first tap and launches on the second: the cue must not linger and fire on the next GO
    c, t = setup()
    t.cue_cell(0, 0, 1)
    t.cue_cell(0, 1, 1)
    t.launch_cell(0, 0, 1, "now")
    assert t.state()["cued"] == {"1": [0, 1]}


def test_soup_is_a_reveal_of_the_new_clip_over_the_whole_old_one_with_a_soft_default():
    c, t = setup(cut=False)
    c.apply(dict(cmd="layer_set", layer=0, transition=dict(kind="soup", unit="seconds", seconds=12.0)))
    assert c.layers[0].transition["soft"] == pytest.approx(0.3)
    launch(t, 0)
    t.tick(1 / 60, clk(4.0), {})
    launch(t, 1, beat=4.0)
    old, new = draws(t.tick(1 / 60, clk(5.0), {}), 0)
    assert old["reveal"] is None and old["opacity"] == pytest.approx(1.0)
    assert new["reveal"]["kind"] == "soup" and new["reveal"]["soft"] == pytest.approx(0.3) and new["opacity"] == pytest.approx(1.0)


def test_a_column_is_a_whole_scene_layers_with_an_empty_cell_stop():
    """Cue a column and GO: a layer that has no clip in that column stops, so nothing from the scene before stays on
    screen. A layer set to ignore columns keeps playing."""
    c, t = setup(cells=((0, 0, "a"), (1, 0, "b"), (2, 0, "c"), (0, 1, "a2")))
    plan = launch(t, 0)
    assert names(plan) == {0: ["a"], 1: ["b"], 2: ["c"]}
    c.apply(dict(cmd="layer_set", layer=2, ignore_column=True))
    t.cue_column(0, 1)                                                    # only layer 0 has a clip in column 1
    assert t.state()["cued"] == {"0": [0, 1]} and t.state()["cued_stops"] == [1], "layer 1 will stop; layer 2 ignores columns"
    t.go("now")
    plan = t.tick(1 / 60, clk(0.1), {})
    assert names(plan) == {0: ["a2"], 1: [], 2: ["c"]}, names(plan)


def test_the_preview_is_the_picture_after_go_cued_clips_plus_layers_that_keep_playing():
    """Cue one clip while other layers play: GO changes only that layer, so the preview shows the cued clip together
    with the layers that will still be playing. Cue a whole column and the layers it leaves empty are not in the
    preview, because GO stops them. With nothing cued the preview stays empty."""
    def prev(plan):
        return {l["layer"]: [d["name"] for d in l["draws"]] for l in plan["preview"]}
    c, t = setup(cells=((0, 0, "a"), (1, 0, "b"), (2, 0, "c"), (0, 1, "a2")))
    plan = launch(t, 0)
    assert prev(plan) == {}, "nothing cued: nothing in the preview"
    t.cue_cell(0, 0, 1)
    plan = t.tick(1 / 60, clk(0.5), {})
    assert prev(plan) == {0: ["a2"], 1: ["b"], 2: ["c"]}, prev(plan)
    assert names(plan) == {0: ["a"], 1: ["b"], 2: ["c"]}, "the output is untouched until GO"
    t.go("now")
    after = t.tick(1 / 60, clk(0.6), {})
    assert names(after) == {0: ["a2"], 1: ["b"], 2: ["c"]}, "and GO gives what the preview showed"
    t.cue_column(0, 1)                                                    # a whole scene: layers 1 and 2 will stop
    plan = t.tick(1 / 60, clk(0.7), {})
    assert prev(plan) == {0: ["a2"]}, prev(plan)
    c.apply(dict(cmd="layer_set", layer=2, ignore_column=True))
    t.cue_column(0, 0)
    plan = t.tick(1 / 60, clk(0.8), {})
    assert prev(plan) == {0: ["a"], 1: ["b"], 2: ["c"]}, "a layer that ignores columns stays in the preview"


# ---------------------------------------------------------------- cue only this / take a layer out of the cue

def _preview_names(plan):
    return {l["layer"]: [d["name"] for d in l["draws"]] for l in plan["preview"]}


def test_cue_only_cues_one_cell_and_stops_every_other_layer_on_go():
    _, t = setup()
    launch(t, 0)                                                  # bg on layer 0, main on layer 1
    t.cue_only(0, 1, 1)
    st = t.state()
    assert st["cued"] == {"1": [0, 1]} and st["cued_stops"] == [0, 2]
    assert _preview_names(t.tick(1 / 60, clk(0.5), {})) == {1: ["main2"]}   # the preview is only that clip
    t.go("now")
    assert names(t.tick(1 / 60, clk(1.0), {})) == {0: [], 1: ["main2"], 2: []}


def test_cue_only_after_a_column_cue_replaces_it():
    _, t = setup()
    launch(t, 0)
    t.cue_column(0, 1)
    t.cue_only(0, 0, 1)
    assert t.state()["cued"] == {"0": [0, 1]} and t.state()["cued_stops"] == [1, 2]


def test_cue_only_leaves_ignore_column_layers_playing():
    c, t = setup()
    launch(t, 0)
    c.apply(dict(cmd="layer_set", layer=0, ignore_column=True))
    t.cue_only(0, 1, 1)
    assert t.state()["cued_stops"] == [2]
    t.go("now")
    assert names(t.tick(1 / 60, clk(1.0), {}))[0] == ["bg"]


def test_uncue_takes_one_layer_out_of_a_column_cue():
    _, t = setup()
    launch(t, 0)
    t.cue_column(0, 1)
    t.uncue(0)
    assert t.state()["cued"] == {"1": [0, 1]}
    t.go("now")
    assert names(t.tick(1 / 60, clk(1.0), {}))[0] == ["bg"]


def test_uncue_removes_a_cued_stop_too_and_is_harmless_when_nothing_is_cued():
    _, t = setup()
    launch(t, 0)
    t.cue_only(0, 1, 1)
    t.uncue(0)                                                    # layer 0 no longer stops on GO
    assert t.state()["cued_stops"] == [2]
    t.uncue(1)
    t.uncue(2)
    assert t.state()["cued"] == {} and t.state()["cued_stops"] == []
    t.uncue(1)                                                    # nothing cued: no error


def test_uncue_rejects_a_bad_layer():
    _, t = setup()
    with pytest.raises((ValueError, IndexError)):
        t.uncue(9)


def test_cue_only_on_an_empty_cell_stops_every_layer():
    _, t = setup()
    launch(t, 0)
    t.cue_only(0, 1, 3)                                           # nothing in that cell: the next scene is empty
    st = t.state()
    assert st["cued"] == {} and st["cued_stops"] == [0, 1, 2]
    assert _preview_names(t.tick(1 / 60, clk(0.5), {})) == {}
    t.go("now")
    assert names(t.tick(1 / 60, clk(1.0), {})) == {0: [], 1: [], 2: []}


def test_cue_cell_after_cue_only_adds_that_layer_back_into_the_scene():
    _, t = setup()
    launch(t, 0)
    t.cue_only(0, 1, 1)
    t.cue_cell(0, 0, 1)                                           # build the scene up: layer 0 plays bg2 instead of stopping
    st = t.state()
    assert st["cued"] == {"0": [0, 1], "1": [0, 1]} and st["cued_stops"] == [2]
    t.go("now")
    assert names(t.tick(1 / 60, clk(1.0), {})) == {0: ["bg2"], 1: ["main2"], 2: []}


def test_cancel_after_cue_only_drops_the_stops_too():
    _, t = setup()
    launch(t, 0)
    t.cue_only(0, 1, 1)
    t.cancel()
    assert t.state()["cued"] == {} and t.state()["cued_stops"] == []
    t.go("now")
    assert names(t.tick(1 / 60, clk(1.0), {})) == {0: ["bg"], 1: ["main"], 2: []}


def test_cue_only_waits_for_the_launch_unit_like_any_cue():
    _, t = setup()
    launch(t, 0)
    t.tick(1 / 60, clk(1.0), {})
    t.cue_only(0, 1, 1)
    t.go("bar")                                                   # 4 beats to a bar: lands on beat 4
    assert names(t.tick(1 / 60, clk(2.0), {})) == {0: ["bg"], 1: ["main"], 2: []}
    assert names(t.tick(1 / 60, clk(4.05), {})) == {0: [], 1: ["main2"], 2: []}


def test_cue_only_on_an_effect_layer_does_nothing_and_leaves_effect_layers_out():
    c, t = setup()
    c.apply(dict(cmd="layer_add", fx_layer=True))                 # layer 3: an effect layer
    launch(t, 0)
    t.cue_only(0, 3, 1)
    assert t.state()["cued"] == {} and t.state()["cued_stops"] == []
    t.cue_only(0, 1, 1)
    assert 3 not in t.state()["cued_stops"]


def test_cue_only_rejects_a_bad_deck_column_or_layer():
    _, t = setup()
    for args in ((5, 0, 0), (0, 0, 99), (0, 9, 0)):
        with pytest.raises((ValueError, IndexError)):
            t.cue_only(*args)
    assert t.state()["cued"] == {}


def test_uncue_with_nothing_cued_after_go_changes_nothing():
    _, t = setup()
    launch(t, 0)
    t.uncue(0)
    assert names(t.tick(1 / 60, clk(1.0), {})) == {0: ["bg"], 1: ["main"], 2: []}


def test_uncue_every_layer_leaves_go_with_nothing_to_do():
    _, t = setup()
    launch(t, 0)
    t.cue_column(0, 1)
    for i in range(3):
        t.uncue(i)
    assert t.state()["cued"] == {} and t.state()["cued_stops"] == []
    t.go("now")
    assert names(t.tick(1 / 60, clk(1.0), {})) == {0: ["bg"], 1: ["main"], 2: []}


def test_the_footage_pulse_signal_speeds_the_playhead_for_a_frame_and_nothing_without_it():
    _, t = setup()
    launch(t, 0)
    d0 = draws(t.tick(1 / 60, clk(0.5), {}), 0)[0]["position"]
    plain = draws(t.tick(1 / 60, clk(1.0), {}), 0)[0]["position"]
    assert plain == pytest.approx(0.25)                                 # no signal: exactly the beat clock
    _, t2 = setup()
    launch(t2, 0)
    draws(t2.tick(1 / 60, clk(0.5), {}), 0)
    fast = draws(t2.tick(1 / 60, clk(1.0), {"rx.pulse": 0.1}), 0)[0]["position"]
    assert fast == pytest.approx((0.5 + 0.5 * 1.1) / 4.0)
    slow = draws(setup()[1].tick(1 / 60, clk(0.0), {"rx.pulse": -0.1}), 0)
    assert slow is not None
