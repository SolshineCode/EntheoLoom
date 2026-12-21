"""Long clips in the composition and the transport: kind long plays on time, play modes, play-to-end protection
against automatic drivers (the hand always wins), and the stable layer. Pure Python."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from stage import model as md  # noqa: E402
from stage import transport as tp  # noqa: E402

FPS = 30.0


def loop(name, beats=4.0):
    return dict(id=f"id-{name}", name=name, beats=beats, frames=48, fps=24.0)


def long_clip(name, seconds=10.0, play="once_hold", protect=None):
    d = dict(id=f"id-{name}", name=name, beats=seconds * 2, frames=int(seconds * FPS), fps=FPS, kind="long", play=play)
    if protect is not None:
        d["protect"] = protect
    return d


def clk(beat, bpm=120.0, epoch=0):
    return dict(beat=beat, bpm=bpm, epoch=epoch)


def setup(cells, layers=2, columns=4):
    c = md.Composition.new(layers=layers, columns=columns)
    for layer, col, cl in cells:
        c.apply(dict(cmd="slot_set", deck=0, layer=layer, column=col, clip=cl))
    for i in range(layers):
        c.apply(dict(cmd="layer_set", layer=i, transition=dict(kind="cut", beats=0)))
    t = tp.Transport(c, seed=1)
    t.tick(1 / 60, clk(0.0), {})
    return c, t


def run(t, start, end, step=0.05, bpm=120.0):
    """Tick the clock from beat `start` to `end` (step in beats), returning the last plan."""
    b, plan = start, None
    while b < end - 1e-9:
        b = min(b + step, end)
        plan = t.tick(step * 60.0 / bpm, clk(b, bpm), {})
    return plan


def playing(t, layer):
    return (t.state()["playing"].get(str(layer)) or {}).get("name")


# ---------------------------------------------------------------- the model

def test_a_long_clip_slot_runs_free_and_is_protected_by_default():
    c, _ = setup([(0, 0, long_clip("film"))])
    s = c.decks[0].slots[(0, 0)]
    assert s.kind == "long" and s.sync == "free" and s.play == "once_hold" and s.protected
    assert md.ClipSlot(loop("x")).protected is False and md.ClipSlot(loop("x")).kind == "loop"
    back = md.ClipSlot.from_json(s.to_json())
    assert back.kind == "long" and back.protected and back.sync == "free"
    c.apply(dict(cmd="slot_opts", deck=0, layer=0, column=0, protect=False))
    assert c.decks[0].slots[(0, 0)].protected is False


def test_an_old_clip_dict_and_an_old_show_load_unchanged():
    s = md.ClipSlot(loop("old"))
    assert s.to_json()["clip"] == loop("old")
    raw = s.to_json()
    raw.pop("protect")
    assert md.ClipSlot.from_json(raw).protect is None


def test_layer_stable_option_saves_and_loads():
    c, _ = setup([])
    c.apply(dict(cmd="layer_set", layer=0, stable=True))
    assert c.layers[0].stable is True
    assert md.Layer.from_json(c.layers[0].to_json(), "x").stable is True
    assert md.Layer.from_json({"name": "old"}, "x").stable is False
    with pytest.raises(ValueError):
        c.apply(dict(cmd="layer_set", layer=0, stable="yes"))


# ---------------------------------------------------------------- playback

def test_a_long_clip_position_runs_on_time_not_beats():
    c, t = setup([(0, 0, long_clip("film", seconds=10.0))])
    t.launch_cell(0, 0, 0, "now")
    plan = run(t, 0.0, 4.0, bpm=120.0)                       # 4 beats at 120 BPM = 2 s of a 10 s clip
    d = plan["layers"][0]["draws"][0]
    assert d["frame"] == pytest.approx(60, abs=2)
    t2 = setup([(0, 0, long_clip("film", seconds=10.0))])[1]
    t2.launch_cell(0, 0, 0, "now")
    plan = run(t2, 0.0, 4.0, bpm=60.0)                       # the same 4 beats at 60 BPM = 4 s
    assert plan["layers"][0]["draws"][0]["frame"] == pytest.approx(120, abs=2)


def test_launch_of_a_long_clip_is_still_quantized_to_the_bar():
    c, t = setup([(0, 0, long_clip("film"))])
    t.tick(1 / 60, clk(1.3), {})
    t.launch_cell(0, 0, 0, "bar")
    assert t.state()["pending"]["target"] == 4.0
    run(t, 1.3, 3.9)
    assert playing(t, 0) is None
    run(t, 3.9, 4.1)
    assert playing(t, 0) == "film"


def test_once_hold_holds_the_last_frame_and_loop_wraps():
    c, t = setup([(0, 0, long_clip("hold", seconds=2.0)), (1, 0, long_clip("ring", seconds=2.0, play="loop"))])
    t.cue_column(0, 0)
    t.go("now")
    plan = run(t, 0.0, 6.0)                                  # 3 s at 120 BPM: past the 2 s end
    a, b = plan["layers"][0]["draws"][0], plan["layers"][1]["draws"][0]
    assert a["frame"] == a["frames"] - 1
    assert b["frame"] == pytest.approx(30, abs=2)            # 3 s into a 2 s loop: 1 s in


def test_once_next_advances_to_the_next_cell_at_the_end():
    c, t = setup([(0, 0, long_clip("one", seconds=2.0, play="once_next")), (0, 2, loop("after"))])
    t.launch_cell(0, 0, 0, "now")
    run(t, 0.0, 3.8)                                         # 1.9 s: still playing
    assert playing(t, 0) == "one"
    run(t, 3.8, 4.4)
    assert playing(t, 0) == "after"


def test_state_shows_length_time_left_play_mode_and_protection():
    c, t = setup([(0, 0, long_clip("film", seconds=10.0))])
    t.launch_cell(0, 0, 0, "now")
    run(t, 0.0, 4.0)
    p = t.state()["playing"]["0"]
    assert p["long"] and p["protected"] and p["play"] == "once_hold" and p["length_s"] == pytest.approx(10.0)
    assert p["left_s"] == pytest.approx(8.0, abs=0.1)


# ---------------------------------------------------------------- play to the end

def auto(t, fn, *a, **kw):
    t.auto = True
    try:
        return fn(*a, **kw)
    finally:
        t.auto = False


def test_an_automatic_launch_waits_for_a_protected_clip_to_end():
    c, t = setup([(0, 0, long_clip("film", seconds=4.0)), (0, 1, loop("next"))])
    t.launch_cell(0, 0, 0, "now")
    run(t, 0.0, 2.0)                                         # 1 s into a 4 s clip
    auto(t, t.launch_cell, 0, 0, 1, "bar")                   # the bar is beat 4: the clip ends at beat 8
    assert t.state()["pending"]["unit"] == "end"
    run(t, 2.0, 7.9)
    assert playing(t, 0) == "film"
    run(t, 7.9, 8.2)
    assert playing(t, 0) == "next"


def test_an_automatic_stop_and_go_also_wait():
    c, t = setup([(0, 0, long_clip("film", seconds=3.0)), (0, 1, loop("next"))])
    t.launch_cell(0, 0, 0, "now")
    run(t, 0.0, 0.05)
    auto(t, t.stop_layer, 0, "now")
    run(t, 0.05, 5.8)
    assert playing(t, 0) == "film"
    run(t, 5.8, 6.2)
    assert playing(t, 0) is None
    t.launch_cell(0, 0, 0, "now")
    run(t, 6.2, 6.3)
    t.cue_column(0, 1)
    auto(t, t.go, "now")
    run(t, 6.3, 8.0)
    assert playing(t, 0) == "film"


def test_a_hand_launch_replaces_the_protected_clip_at_once_and_drops_the_wait():
    c, t = setup([(0, 0, long_clip("film", seconds=10.0)), (0, 1, loop("auto")), (0, 2, loop("hand"))])
    t.launch_cell(0, 0, 0, "now")
    run(t, 0.0, 1.0)
    auto(t, t.launch_cell, 0, 0, 1, "now")
    t.launch_cell(0, 0, 2, "now")                            # the performer, by hand
    run(t, 1.0, 1.2)
    assert playing(t, 0) == "hand"
    run(t, 1.2, 24.0)
    assert playing(t, 0) == "hand" and t.state()["pending"] is None


def test_protection_can_be_switched_off_and_a_loop_clip_is_not_held():
    c, t = setup([(0, 0, long_clip("film", seconds=10.0, protect=False)), (0, 1, loop("next")),
                  (1, 0, loop("short")), (1, 1, loop("other"))])
    t.cue_column(0, 0)
    t.go("now")
    run(t, 0.0, 1.0)
    t.cue_column(0, 1)
    auto(t, t.go, "now")
    run(t, 1.0, 1.2)
    assert playing(t, 0) == "next" and playing(t, 1) == "other"


def test_a_looping_long_clip_is_replaced_at_the_end_of_its_pass():
    c, t = setup([(0, 0, long_clip("ring", seconds=2.0, play="loop")), (0, 1, loop("next"))])
    t.launch_cell(0, 0, 0, "now")
    run(t, 0.0, 5.0)                                         # 2.5 s: in its second pass, which ends at 4 s = beat 8
    auto(t, t.launch_cell, 0, 0, 1, "now")
    run(t, 5.0, 7.9)
    assert playing(t, 0) == "ring"
    run(t, 7.9, 8.2)
    assert playing(t, 0) == "next"


def test_a_tempo_change_never_makes_the_wait_end_early():
    c, t = setup([(0, 0, long_clip("film", seconds=4.0)), (0, 1, loop("next"))])
    t.launch_cell(0, 0, 0, "now")
    run(t, 0.0, 0.05)
    auto(t, t.launch_cell, 0, 0, 1, "now")
    run(t, 0.05, 4.0, bpm=120.0)                             # 2 s played
    run(t, 4.0, 11.5, bpm=240.0)                             # 7.5 beats at 240 BPM = 1.875 s: 3.875 s played
    assert playing(t, 0) == "film"
    run(t, 11.5, 12.6, bpm=240.0)
    assert playing(t, 0) == "next"


def test_the_stable_layer_is_only_changed_by_automatic_drivers_at_its_clip_end():
    c, t = setup([(0, 0, loop("bed", beats=8.0)), (0, 1, loop("other"))])
    c.apply(dict(cmd="layer_set", layer=0, stable=True))
    t.launch_cell(0, 0, 0, "now")
    run(t, 0.0, 2.0)
    assert t.protected_layers() == [0]
    auto(t, t.launch_cell, 0, 0, 1, "now")
    run(t, 2.0, 7.9)
    assert playing(t, 0) == "bed"
    run(t, 7.9, 8.2)
    assert playing(t, 0) == "other"
    t.launch_cell(0, 0, 0, "now")                            # by hand: at once
    run(t, 8.2, 8.3)
    assert playing(t, 0) == "bed"


def test_the_clip_autopilot_is_an_automatic_driver():
    c, t = setup([(0, 0, long_clip("film", seconds=3.0, play="loop")), (0, 1, loop("next"))])
    c.apply(dict(cmd="layer_set", layer=0, autopilot=dict(action="next", after=1, unit="bars")))
    t.autopilot_on = True
    t.launch_cell(0, 0, 0, "now")
    run(t, 0.0, 5.0)                                          # one bar is 2 s; the clip's pass ends at 3 s = beat 6
    assert playing(t, 0) == "film"
    run(t, 5.0, 6.3)
    assert playing(t, 0) == "next"


# ---------------------------------------------------------------- the library index

def test_the_library_index_carries_kind_and_playback_into_the_slot(tmp_path):
    from loopkit import library as lk_lib
    from loopkit import sidecar as lk_sc
    from stage import library as sl

    def make(slug, **kw):
        p = lk_lib.clip_paths(tmp_path, slug, ".mov")
        p.dir.mkdir(parents=True)
        p.video.write_bytes(b"x")
        lk_sc.save(p.sidecar, lk_sc.new_sidecar(video=p.video_name, width=64, height=32, fps=30, frames=900,
                                                beats=60, codec="hap", **kw))

    make("film", kind="long", playback=dict(mode="loop", protect=True))
    make("plain")
    with sl.Library(tmp_path, tmp_path / "idx.sqlite", create=True) as lib:
        lib.rescan()
        film, plain = lib.search(text="film")[0], lib.search(text="plain")[0]
        assert film.is_long and film.as_dict()["kind"] == "long"
        assert film.slot_clip()["kind"] == "long" and film.slot_clip()["play"] == "loop" and film.slot_clip()["protect"]
        assert not plain.is_long and set(plain.slot_clip()) == {"id", "name", "beats", "frames", "fps"}
        s = md.ClipSlot(film.slot_clip())
        assert s.sync == "free" and s.play == "loop" and s.protected


def test_the_panel_shows_length_time_left_play_mode_protection_and_the_stable_switch():
    panel = Path(__file__).resolve().parents[2] / "stage" / "panel"
    clip = (panel / "clip_opts.js").read_text(encoding="utf-8")
    layer = (panel / "layer_opts.js").read_text(encoding="utf-8")
    assert "once_next: 'Play once, then next'" in clip
    assert "'Play to end'" in clip and "send({ protect:" in clip
    assert "left_s" in clip and "Long clip, " in clip
    assert "'Stable layer'" in layer and "set({ stable: v })" in layer
    assert "once_next" in md.PLAYS
