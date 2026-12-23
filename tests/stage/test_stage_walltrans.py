"""The `blocks` transition's clockwork (stage.walltrans, stage.transport): the scene changes only behind a whole wall, and nothing jumps."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import model as md, walltrans as wt  # noqa: E402
from test_stage_transport import clk, draws, launch, setup  # noqa: E402

DT = 1 / 60


def show(beats=8.0, layers=2, **more):
    c, t = setup(cells=((0, 0, "a"), (1, 0, "a2"), (0, 1, "b"), (1, 1, "b2"), (0, 2, "c"), (1, 2, "c2")), layers=layers)
    launch(t, 0)
    t.tick(DT, clk(1.0), {})
    for i in range(layers):
        c.apply(dict(cmd="layer_set", layer=i, transition=dict(dict(kind="blocks", beats=beats), **more)))
    return c, t


class Player:
    """Plays on at 60 frames a second (120 bpm) and checks each step: no visible change unless the wall is whole, and the wall itself never jumps."""

    def __init__(self, t, beat=1.0 + 2 * DT):
        self.t, self.beat, self.seen, self.phase = t, beat, None, None

    def go(self, column=None, frames=1, stop=False):
        if column is not None:
            self.t.cue_column(0, column)
            self.t.go("now")
        if stop:
            self.t.stop_layer(0, "now")
        for _ in range(frames):
            self.plan = self.t.tick(DT, clk(self.beat), {})
            self.beat += 2 * DT
            wall = self.plan["wall"]
            phase = wall["phase"] if wall else 0.0
            seen = {i: {d["name"]: d["opacity"] for d in draws(self.plan, i) if d["opacity"] > 0} for i in (0, 1)}
            if self.seen is not None:
                for i in seen:
                    for k in set(seen[i]) | set(self.seen[i]):
                        step = abs(seen[i].get(k, 0.0) - self.seen[i].get(k, 0.0))
                        assert step < 0.2, ("a scene never jumps", i, k, step, phase)
                        assert step < 1e-9 or wt.SWEEP <= phase <= wt.BREAK, ("only behind a whole wall", phase)
                ends = min(abs(phase - self.phase), abs(phase - self.phase + 1), abs(phase - self.phase - 1))
                assert ends < 0.02, ("the wall never jumps", self.phase, phase)
            self.seen, self.phase = seen, phase
        return {i: set(v) for i, v in self.seen.items()}


def test_the_scene_changes_behind_the_wall_and_it_breaks_open_on_the_beat():
    _, t = show()
    p = Player(t)
    p.go(1, 60)
    assert p.seen[0] == {"a": 1.0} and 0.2 < p.phase < 0.3
    p.go(frames=60)                                                 # 4 of the 8 beats
    assert p.seen == {0: {"b": 1.0}, 1: {"b2": 1.0}} and p.phase == pytest.approx(wt.BREAK, abs=0.01)
    p.go(frames=125)
    assert p.plan["wall"] is None and p.seen[0] == {"b": 1.0} and not t.wall_done


def test_in_seconds_and_the_other_way_round():
    _, t = show(unit="seconds", seconds=2.0, back=True)
    p = Player(t)
    p.go(1, 3)
    assert p.plan["wall"]["phase"] > 0.95 and p.plan["wall"]["dir"] == -1 and p.seen[0] == {"a": 1.0}
    p.go(frames=125)
    assert p.plan["wall"] is None and p.seen[0] == {"b": 1.0}


def test_a_wall_that_shows_already_starts_with_the_push_and_is_gone_at_the_end():
    _, t = show()
    t.wall_shows = True
    p = Player(t)
    p.phase = wt.SWEEP
    p.go(1, 1)
    assert p.phase == pytest.approx(wt.SWEEP, abs=0.005)
    p.go(frames=120)
    assert p.phase == pytest.approx(wt.BREAK, abs=0.01)
    p.go(frames=125)
    assert p.plan["wall"] is None and t.wall_done


@pytest.mark.parametrize("at", [10, 40, 60])
def test_the_old_scene_again_before_the_change_takes_the_blocks_off_again(at):
    _, t = show()
    p = Player(t)
    p.go(1, at)
    p.go(0, at + 40)
    assert p.plan["wall"] is None and p.go() == {0: {"a"}, 1: {"a2"}}


@pytest.mark.parametrize("at", [5, 50, 95, 99, 104, 118, 150, 230])
@pytest.mark.parametrize("then", [0, 2])
def test_another_launch_at_any_moment_ends_well(at, then):
    _, t = show()
    p = Player(t)
    p.go(1, at)
    p.go(then, 700)
    want = {0: {0: {"a"}, 1: {"a2"}}, 2: {0: {"c"}, 1: {"c2"}}}[then]
    assert p.plan["wall"] is None and p.go() == want
    assert all(st.tr is None and st.out is None for st in t._layers.values())


def test_one_layer_may_change_later_and_a_stop_goes_through_the_wall_too():
    _, t = show()
    p = Player(t)
    t.launch_cell(0, 0, 1, "now")
    p.go(frames=30)
    t.launch_cell(0, 1, 1, "now")                                    # joins the same wall
    p.go(frames=95)
    assert p.go() == {0: {"b"}, 1: {"b2"}}
    p.go(frames=200)
    p.go(stop=True, frames=300)
    assert p.go() == {0: set(), 1: {"b2"}} and p.plan["wall"] is None


def test_a_cut_or_a_fade_in_the_middle_takes_what_is_seen():
    c, t = show()
    p = Player(t)
    p.go(1, 40)
    for i in (0, 1):
        c.apply(dict(cmd="layer_set", layer=i, transition=dict(kind="fade", beats=2)))
    t.cue_column(0, 2)
    t.go("now")
    plan = t.tick(DT, clk(p.beat), {})
    assert {d["name"] for d in draws(plan, 0) if d["opacity"] > 0.5} == {"a"}, "the fade starts from the clip that was seen"
    for i in range(200):
        plan = t.tick(DT, clk(p.beat + 2 * i * DT), {})
    assert plan["wall"] is None and [d["name"] for d in draws(plan, 0)] == ["c"]


def test_the_kind_is_known_and_cleaned():
    assert md.TRANSITIONS[-1] == "blocks"
    tr = md.clean_transition(dict(kind="blocks", beats=8))
    assert tr["back"] is False and tr["soft"] == 0.35 and "back" not in md.clean_transition(dict(kind="fade", beats=1))
    with pytest.raises(ValueError):
        md.clean_transition(dict(kind="blocks", beats=8, back="yes"))
