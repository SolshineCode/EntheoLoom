"""The drop (stage.mapping.drop): dark for two beats, open on the bar line, taken back by a second press. The timing alone, then through the running program."""
import math

import pytest

from stage.mapping import drop as D
from stage.mapping.neon import Sweeps


def run(d, beats, start=0.0, bpm=120.0, bar=4.0, calm=False, much=0.7, frozen=lambda b: False, press=()):
    """[(beat, how far the wall is lit, how much it is played, state, come), ...] at 60 frames a second."""
    out, press, s = [], sorted(press), Sweeps()
    for k in range(int(beats * 60 / bpm * 60)):
        beat = start + k * bpm / 3600
        d.clock(beat, bar, bpm)
        while press and beat >= press[0]:
            press.pop(0)
            d.press()
        natural = s.played(much, beat / 4, calm)
        if not frozen(beat):
            d.frame(1 / 60, calm, natural[1])
        a = d.act(natural)
        out.append((beat, a[1], a[0], d.state, d.come, d.light, d.broke))
    return out


def steps(x):
    return max(abs(a - b) for a, b in zip(x, x[1:]))


def at(rows, beat):
    return min(rows, key=lambda r: abs(r[0] - beat))


@pytest.mark.parametrize("bpm", [90.0, 128.0, 175.0])
def test_dark_for_two_beats_and_open_on_the_bar_line(bpm):
    rows = run(D.Drop(), 60, start=64.0, bpm=bpm, press=[84.5])
    assert at(rows, 85.9)[1] == pytest.approx(1.6), "until then nothing is seen of it"
    assert at(rows, 87.9)[1] < 0.25 and at(rows, 87.9)[5] < 0.12
    assert [round(r[0], 1) for r in rows if r[6]] == [pytest.approx(88.0, abs=0.06)], "once, and on the line"
    assert at(rows, 88 + 0.55 * bpm / 60)[1] > 1.55, "half a second later it is wide open"
    assert steps([r[1] for r in rows]) <= max(steps([Sweeps().played(0.7, r[0] / 4, False)[1] for r in rows]), 0.13) * 1.01, "and nowhere more of a step than the phrase itself has at its end"
    assert rows[-1][3] is None and at(rows, 118)[1] == Sweeps().played(0.7, 118 / 4, False)[1], "afterwards the phrase goes on as it would have"


def test_too_near_a_bar_line_it_takes_the_next_one():
    d = D.Drop()
    for beat, goal in ((0.0, 4.0), (1.9, 4.0), (2.0, 4.0), (2.1, 8.0), (3.9, 8.0)):
        d.clock(beat, 4.0, 120.0)
        assert d.press() == "waiting" and d.target == goal
        assert d.press() is None
    assert d.press(16.0) == "waiting" and d.target == 16.0, "or on a longer line"


def test_a_second_press_takes_it_back_also_in_the_dark():
    rows = run(D.Drop(), 24, start=16.0, press=[20.5, 23.5])
    assert at(rows, 23.4)[1] < 0.5 and not any(r[6] for r in rows)
    assert at(rows, 24.6)[3] is None and at(rows, 24.6)[1] == Sweeps().played(0.7, 24.6 / 4, False)[1]
    assert steps([r[1] for r in rows]) <= max(steps([Sweeps().played(0.7, r[0] / 4, False)[1] for r in rows]), 0.13) * 1.01


def test_with_the_flash_limiter_everything_takes_its_second():
    rows = run(D.Drop(), 60, start=64.0, bpm=175.0, calm=True, press=[84.5])
    k = next(i for i, r in enumerate(rows) if r[6])
    light = [r[5] for r in rows]
    assert max(abs(a - b) for a, b in zip(light, light[1:])) < 0.035
    assert rows[k + 30][1] < 1.3 and rows[k + 62][1] > 1.55


def test_a_freeze_holds_it_and_it_never_bursts_off_the_beat():
    rows = run(D.Drop(), 40, start=16.0, press=[20.5], frozen=lambda b: 23.0 < b < 25.5)
    held = [r[1] for r in rows if 23.1 < r[0] < 25.4]
    assert [round(r[0]) for r in rows if r[6]] == [28] and all(r[3] == "dark" for r in rows if 23.1 < r[0] < 25.4)
    assert max(held) - min(held) < 1.4


def test_a_clock_that_jumps_leaves_nothing_hanging():
    d = D.Drop()
    d.clock(100.0, 4.0, 120.0)
    d.press()
    d.clock(3.0, 4.0, 120.0)                                            # resync
    d.frame(1 / 60)
    assert d.target == 4.0 and d.left() == 1.0


def test_a_look_that_is_not_played_at_all_goes_dark_too():
    rows = run(D.Drop(), 60, start=64.0, much=0.0, press=[84.5])
    assert at(rows, 87.9)[2] > 0.69 and at(rows, 87.9)[1] < 0.25 and rows[-1][2] == 0.0


def test_hands_go_in_and_break_through_on_the_line():
    rows = run(D.Drop(), 16, start=16.0, bpm=120.0, press=[20.5])
    in_ = [r[4][1] for r in rows if r[4] and r[4][0] == "in"]
    out = [(r[0], r[4][1]) for r in rows if r[4] and r[4][0] == "out"]
    assert in_ == sorted(in_, reverse=True) and in_[-1] < 0.02
    assert min(out, key=lambda r: abs(r[0] - 24.0))[1] == pytest.approx(0.42, abs=0.06) and out[-1][1] > 0.95 and out[-1][0] < 25.0


@pytest.mark.parametrize("bad", [math.nan, None, "x", math.inf])
def test_nonsense_from_a_clock_is_ignored(bad):
    d = D.Drop()
    d.clock(8.0, 4.0, 120.0)
    d.clock(bad, bad, bad)
    assert (d.beat, d.bar, d.bpm) == (8.0, 4.0, 120.0)


# ------------------------------------------------------------------ through the running program

from test_stage_play_desk import eng, errors, launch  # noqa: E402,F401


def tempo(e, bpm=120.0):
    e.go(dict(cmd="bpm", value=bpm), dict(cmd="resync"), frames=2)


def until(e, done, frames=600):
    for _ in range(frames):
        if done():
            return True
        e.go(frames=1)
    return False


def test_without_a_tempo_it_says_so_and_does_nothing(eng):  # noqa: F811
    eng.go(*launch("room_neon"), frames=5)
    eng._tempo_src = None
    eng.go(dict(cmd="drop"), frames=2)
    assert any("where the bar is" in x for x in errors(eng)) and eng.mapping.room.drop.state is None


def test_without_a_look_it_says_so(eng):  # noqa: F811
    tempo(eng)
    eng.go(dict(cmd="drop"), frames=2)
    assert any("no look is on the wall" in x for x in errors(eng)) and eng.mapping.room.drop.state is None


def test_the_wall_bursts_open_on_a_bar_and_playing_hands_come_out_on_it(eng):  # noqa: F811
    tempo(eng)
    eng.go(*launch("room_neon"), *launch("room_blocks", 1), *launch("room_hands", 2), frames=300)
    drop = eng.mapping.room.drop
    eng.go(dict(cmd="drop"), frames=1)
    assert drop.state in ("waiting", "dark") and eng.mapping.packet()["drop"]["beats"] >= 2
    cells = lambda: {x.kind: x.source["cell"].sweeps for x in eng.mapping.room.over}
    assert until(eng, lambda: drop.left() is not None and drop.left() < 0.9)
    assert cells()["neon"].act[1] < 0.3 and cells()["blocks"].act[1] < 0.3 and max(o.x[18] for o in cells()["hands"].hands.each) < 0.3, "all is dark, the hands are in the wall"
    assert until(eng, lambda: drop.broke)
    beat = eng._plan["beat"]
    assert min(beat % 4, 4 - beat % 4) < 0.06
    eng.go(frames=30)
    assert cells()["neon"].act[1] > 1.4 and cells()["blocks"].act[1] > 1.4 and min(o.x[18] for o in cells()["hands"].hands.each) > 0.9 and cells()["hands"].hands.since < 0.6
    assert errors(eng) == []


def test_chosen_hands_are_launched_only_on_the_beat_and_taken_back_without_a_trace(eng):  # noqa: F811
    tempo(eng)
    eng.go(*launch("room_neon"), dict(cmd="slot_from_generator", deck=0, layer=2, column=0, generator="room_hands"), dict(cmd="select", cell=[0, 2, 0]), frames=60)
    drop, plays = eng.mapping.room.drop, lambda: eng.transport._layers.get(eng.comp.layers[2].uid)
    on = lambda: plays() is not None and plays().cur is not None
    eng.go(dict(cmd="drop"), frames=1)
    assert drop.hands is not None and until(eng, lambda: drop.left() < 0.4) and not on()
    eng.go(dict(cmd="drop"), frames=30)
    assert drop.state is None and not on() and [x.kind for x in eng.mapping.room.over] == ["neon"]
    eng.go(dict(cmd="drop"), frames=1)
    assert until(eng, lambda: drop.broke)
    hands = next(x.source["cell"] for x in eng.mapping.room.over if x.kind == "hands")
    eng.go(frames=40)
    now = [x for x in eng.mapping.room.over if x.kind == "hands"]
    assert on() and len(now) == 1 and now[0].source["cell"] is hands and now[0].much == 1.0 and min(o.x[18] for o in hands.sweeps.hands.each) > 0.9
    assert errors(eng) == []


def test_freeze_holds_it_in_the_dark_and_blackout_wins(eng):  # noqa: F811
    tempo(eng)
    eng.go(*launch("room_neon"), frames=30)
    drop = eng.mapping.room.drop
    eng.go(dict(cmd="drop"), frames=1)
    assert until(eng, lambda: drop.left() < 0.8)
    cell = eng.mapping.room.over[0].source["cell"]
    held = cell.sweeps.act
    eng.go(dict(cmd="freeze", op="on"), frames=90)
    assert drop.state == "dark" and eng.mapping.room.over[0].source["cell"].sweeps.act == held
    eng.go(dict(cmd="freeze", op="off"), dict(cmd="blackout", op="on"), frames=2)
    assert until(eng, lambda: drop.broke) and eng.mapping.room.level == 0.0, "it goes on unseen"
    beat = eng._plan["beat"]
    assert min(beat % 4, 4 - beat % 4) < 0.06, "and not off the beat, although a bar line passed in the freeze"


def test_a_room_look_without_a_phrase_goes_dark_with_its_brightness_and_gets_it_back(eng):  # noqa: F811
    tempo(eng)
    eng.go(dict(cmd="set", path="comp/room_on", value=1), dict(cmd="set", path="comp/room_kind", value=0), dict(cmd="set", path="comp/room_strength", value=1.5), frames=5)
    room = eng.mapping.room
    eng.go(dict(cmd="drop"), frames=1)
    assert until(eng, lambda: room.drop.left() < 0.6) and room.values["room_strength"] < 0.2 and eng.comp.bank.base("room_strength") == 1.5
    assert until(eng, lambda: room.drop.state is None, 1800) and room.values["room_strength"] == 1.5


def test_a_pad_and_the_assistant_can_press_it():
    from stage import assistant as A, midi as M
    assert M.target_kind("drop") == "action" and "drop" in A.allowed_commands() and A.next_refusal(dict(cmd="drop"))
    assert A.asks_for_drop("do the drop on the next phrase") and not A.asks_for_drop("make it darker, slowly") and not A.asks_for_drop(None)
