"""stage.lean.mapping_out: the bounded size of the mapped picture and the ladder that turns things down, without a graphics card."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.lean import mapping_out as M  # noqa: E402


def test_the_mapped_picture_keeps_the_windows_shape_inside_its_limit():
    assert M.bounded((960, 540), 1920, 1080) == (960, 540)
    assert M.bounded((960, 540), 1280, 800) == (864, 540)
    assert M.bounded((960, 540), 854, 480) == (854, 480), "never larger than the window"
    assert M.bounded(None, 1920, 1080) == (1920, 1080) and M.bounded((960, 540), 0, 0) == (0, 0)


def fx(*names):
    return [dict(type=n, values={}) for n in names]


def plan(layers=3, heavy=True, comp=()):
    return dict(master=1.0, comp_fx=fx(*comp), layers=[dict(uid=k, opacity=1.0, fx_layer=False, effects=fx("glow", "hue") if heavy else [],
                                                            draws=[dict(clip_id=f"c{k}", effects=fx("trails"))]) for k in range(layers)])


def test_looks_go_first_then_layers_and_the_plan_itself_is_never_changed():
    p = plan(comp=("glow", "hue"))
    before = repr(p)
    one = M.thinner(p, 1)
    assert [e["type"] for e in one["layers"][0]["effects"]] == ["hue"] and one["layers"][0]["draws"][0]["effects"] == [] and len(one["comp_fx"]) == 1
    two = M.thinner(p, 2)
    assert two["comp_fx"] == [] and all(x["effects"] == [] for x in two["layers"]) and len(two["layers"]) == 3
    assert [x["uid"] for x in M.thinner(p, 3)["layers"]] == [0, 1] and [x["uid"] for x in M.thinner(p, 4)["layers"]] == [0]
    assert repr(p) == before and M.thinner(p, 0) is p


class World:
    def __init__(self, mapped=True, **kw):
        self.t, self.mapped, self.busy, self.gap = 100.0, mapped, False, 1 / 30
        self.m = M.LeanMapping(now=lambda: self.t, mapped=lambda: self.mapped, loading=lambda: self.busy, **kw)
        self.m.window = (1920, 1080)

    def run(self, seconds, p=None, cost=None):
        levels = []
        end = self.t + seconds
        p = p or plan()
        while self.t < end:
            self.m.plan(p)
            gap = self.gap if cost is None else cost(self.m)
            self.t += gap
            self.m.frame(gap)
            if not levels or levels[-1] != self.m.level:
                levels.append(self.m.level)
        return levels


def test_late_pictures_take_the_steps_in_their_order_and_mapping_stays():
    w = World()
    w.gap = 0.05
    assert w.run(60) == [0, 1, 2, 3, 4, 5, 6]
    assert w.m.on and w.m.limit() == (640, 360)
    assert "Nothing more can be turned down" in w.m.packet()["words"] and "20 pictures a second instead of 30" in w.m.packet()["words"]


def test_steps_that_would_change_nothing_are_passed_over():
    w = World()
    w.gap = 0.05
    p = plan(layers=1, heavy=False)
    p["layers"][0]["draws"][0]["effects"] = []
    assert w.run(40, p) == [0, 5, 6]
    w = World(setting=dict(size="640x360"))
    w.gap = 0.05
    assert w.run(40, p) == [0] and w.m.limit() == (640, 360)


def test_it_stops_at_the_step_that_is_enough_and_comes_back_when_it_can():
    w = World()
    w.run(60, cost=lambda m: 0.05 if m.level < 3 else 1 / 30)
    assert w.m.level == 3
    calm = w.m.calm
    w.run(200, cost=lambda m: 0.05 if m.level < 3 else 1 / 30)
    assert w.m.level in (2, 3) and w.m.calm > calm, "a step back that was too early makes it wait longer"
    w.run(3000)
    assert w.m.level == 0


def test_a_hiccup_a_loading_clip_or_a_minimised_window_changes_nothing():
    w = World()
    w.run(20)
    w.gap = 0.2
    w.run(0.5)
    w.gap = 1 / 30
    assert w.run(20) == [0]
    w.busy, w.gap = True, 0.05
    assert w.run(20) == [0]


def test_without_a_mapping_it_does_nothing_at_all():
    w = World(mapped=False)
    w.gap = 0.05
    p = plan()
    assert w.run(30) == [0] and w.m.plan(p) is p and w.m.limit() is None and w.m.packet()["on"] is False


def test_the_person_can_choose_the_size_and_switch_the_ladder_off():
    w = World(setting=dict(size="full", ladder=False))
    w.gap = 0.05
    assert w.run(40) == [0] and w.m.limit() is None
    w.m.configure(dict(size="854x480"))
    w.run(1)
    assert w.m.limit() == (854, 480)
    for bad in (5, {}, dict(size="8k"), dict(ladder="yes"), dict(what=1)):
        with pytest.raises(ValueError):
            M.clean_setting(bad)


def test_the_setting_is_remembered_and_sent_by_command(tmp_path):
    from stage.settings import Settings
    s = Settings(tmp_path / "settings.json")
    s.update(lean_map=dict(size="854x480", ladder=True))
    assert Settings(tmp_path / "settings.json").get("lean_map") == dict(size="854x480", ladder=True)


def test_a_scan_teaches_the_ladder_nothing():
    w = World(scanning=lambda: w.busy_scan)
    w.busy_scan = True
    w.m.stopped(plan())
    w.gap = 0.05
    assert w.run(40, dict(layers=[], comp_fx=[])) == [0]
    w.busy_scan, w.gap = False, 1 / 30
    assert w.m.stopped(plan()) is None and w.run(20) == [0]


def test_the_room_look_goes_with_the_looks_and_comes_back():
    from types import SimpleNamespace
    room = SimpleNamespace(lean="simple", values=dict(room_on=1.0))
    w = World(room=room)
    p = plan(layers=1, heavy=False)
    p["layers"][0]["draws"][0]["effects"] = []
    w.run(30, p, cost=lambda m: 0.05 if room.lean != "off" else 1 / 30)
    assert w.m.level == 2 and room.lean == "off"
    w.mapped = False
    w.m.plan(p)
    assert room.lean == "simple"
