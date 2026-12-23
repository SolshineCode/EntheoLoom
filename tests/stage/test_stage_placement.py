"""stage.placement: choosing the screen for the picture while Stage runs. A choice is a trial: it goes back by itself
unless it is kept, so a picture that covers the panel can never lock anyone out. No window is opened here."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage import app, identify, placement as P  # noqa: E402
from stage.mapping import multiout as M  # noqa: E402
from stage.settings import Settings  # noqa: E402

LAPTOP = ("Generic PnP Monitor", 1920, 1080, 0, 0)
TWIN = ("Generic PnP Monitor", 1920, 1080, 1920, 0)
BEAMER = ("EPSON", 1280, 800, 1920, 0)


class Glfw:
    """Just enough of glfw for a window that can be moved."""
    FLOATING, DECORATED, ICONIFIED = "floating", "decorated", "iconified"

    def __init__(self, monitors):
        self.monitors, self.cb = list(monitors), None
        self.attr = dict(floating=False, decorated=True, iconified=False)
        self.pos, self.size = (100, 90), (1280, 720)

    def get_monitors(self):
        return list(self.monitors)

    def get_video_mode(self, m):
        class VM:
            class size:
                width, height = m[1], m[2]
        return VM

    def get_monitor_pos(self, m):
        return m[3], m[4]

    def get_monitor_name(self, m):
        return m[0].encode()

    def set_monitor_callback(self, cb):
        self.cb = cb

    def get_window_attrib(self, _w, a):
        return self.attr[a]

    def set_window_attrib(self, _w, a, v):
        self.attr[a] = v

    def get_window_pos(self, _w):
        return self.pos

    def get_window_size(self, _w):
        return self.size

    def set_window_pos(self, _w, x, y):
        self.pos = (x, y)

    def set_window_size(self, _w, w, h):
        self.size = (w, h)

    def restore_window(self, _w):
        self.attr["iconified"] = False

    def iconify_window(self, _w):
        self.attr["iconified"] = True

    def plug(self, monitors):
        self.monitors = list(monitors)
        self.cb()


class Rig:
    def __init__(self, tmp_path, monitors, outputs=None, panel_on=0):
        self.t = 0.0
        self.g = Glfw(monitors)
        self.win = app.GlfwWindow(self.g, "win", None, "r", app.output_mode(app.parse_args([])), None)
        self.settings = Settings(tmp_path / "settings.json", log=lambda m: None)
        if outputs:
            self.settings.update(outputs=outputs)
        self.control = M.OutputsControl(self.settings, None)
        self.spawned, self.shown = [], []
        self.placer = P.Placer(self.win, self.control, self.settings, now=lambda: self.t, spawn=self._spawn,
                               panel_on=lambda infos: panel_on, on_moved=self.shown.append)
        self.control.placer = self.placer

    def _spawn(self):
        self.spawned.append(self.t)

        class Proc:
            code = None

            def poll(self):
                return self.code
        self.proc = Proc()
        return self.proc

    def do(self, **kw):
        return self.control.command(dict(cmd="output_place", **kw))

    @property
    def state(self):
        return self.control.packet()["place"]

    def full_on(self, m):
        return self.g.pos == (m[3], m[4]) and self.g.size == (m[1], m[2]) and self.g.attr["floating"] and not self.g.attr["decorated"]


@pytest.fixture
def rig(tmp_path):
    return lambda *a, **k: Rig(tmp_path, *a, **k)


def test_the_packet_lists_the_screens_and_says_where_the_picture_is(rig):
    r = rig([LAPTOP, BEAMER])
    s = r.state
    assert [d["name"] for d in s["displays"]] == ["Generic PnP Monitor", "EPSON"]
    assert s["displays"][1]["w"] == 1280 and s["on"] is None and s["trying"] is None and s["panel"] is None
    r.do(op="look")
    assert r.state["panel"] == 0                                   # the screen the person's own window is on


def test_without_a_placer_the_command_is_refused_and_the_packet_says_none():
    c = M.OutputsControl(None, None)
    assert c.packet()["place"] is None
    with pytest.raises(ValueError):
        c.command(dict(cmd="output_place", op="look"))


@pytest.mark.parametrize("bad", [dict(op="try", display=2), dict(op="try", display=-1), dict(op="try", display=True), dict(op="try", display="x"),
                                 dict(op="nope"), dict(), dict(op="try"), dict(op="keep"), dict(op="back"), dict(op="look", foo=1)])
def test_a_bad_command_changes_nothing(rig, bad):
    r = rig([LAPTOP, BEAMER])
    with pytest.raises(ValueError):
        r.do(**bad)
    assert r.g.pos == (100, 90) and r.state["on"] is None


def test_a_trial_covers_only_that_screen_and_comes_back_by_itself(rig):
    r = rig([LAPTOP, BEAMER])
    r.do(op="try", display=1)
    assert r.full_on(BEAMER) and r.state["on"] == 1
    assert r.state["trying"] == dict(display=1, left_s=P.TRY_S)
    assert r.settings.get("monitor") is None                       # nothing is remembered before it is kept
    r.t = P.TRY_S - 1
    r.placer.service()
    assert r.state["trying"]["left_s"] == 1 and r.full_on(BEAMER)
    r.t = P.TRY_S + 0.1
    r.placer.service()
    assert r.state["trying"] is None and r.state["on"] is None and r.state["went_back"] == 1
    assert r.g.pos == (100, 90) and r.g.size == (1280, 720) and r.g.attr["decorated"] and not r.g.attr["floating"]
    assert r.settings.get("monitor") is None


def test_back_at_once_and_a_second_try_goes_back_to_the_start(rig):
    r = rig([LAPTOP, BEAMER])
    r.do(op="try", display=0)
    r.do(op="try", display=1)
    r.do(op="back")
    assert r.g.pos == (100, 90) and r.g.size == (1280, 720) and r.state["on"] is None and r.state["went_back"] is None


def test_keep_stays_and_is_remembered_for_the_next_start(rig):
    r = rig([LAPTOP, BEAMER])
    r.do(op="try", display=1)
    r.do(op="keep")
    r.t = 1000
    r.placer.service()
    assert r.full_on(BEAMER) and r.state["trying"] is None and r.state["on"] == 1
    assert r.settings.get("monitor") == dict(index=1, name="EPSON", w=1280, h=800)
    assert r.settings.get("outputs") is None                       # no outputs setting is made up
    plan = app.plan_window(app.parse_args([]), dict(monitor=r.settings.get("monitor")), [LAPTOP, BEAMER])
    assert plan["monitor"] == 1
    assert r.shown[-1] == "EPSON"


def test_a_window_again_is_kept_at_once_when_it_already_is_one(rig):
    r = rig([LAPTOP])
    r.do(op="try", display=None)
    assert r.state["trying"] is None and r.state["on"] is None and r.g.pos == (100, 90)
    assert r.settings.get("monitor") is None


def test_from_full_screen_back_to_a_window(rig):
    r = rig([LAPTOP, BEAMER])
    r.do(op="try", display=1)
    r.do(op="keep")
    r.do(op="try", display=None)
    assert r.g.attr["decorated"] and not r.g.attr["floating"] and r.state["on"] is None and r.state["trying"]["display"] is None
    x, y = r.g.pos
    assert 0 <= x < 1920 and 0 < y < 1080                          # its title bar can be reached
    r.do(op="keep")
    assert r.settings.get("monitor") is None


def test_an_outputs_setting_is_brought_into_line(rig):
    r = rig([LAPTOP, BEAMER], outputs=[dict(name="main", display=0, mode="fullscreen"), dict(name="wall", display=5, mode="fullscreen")])
    r.do(op="try", display=1)
    r.do(op="keep")
    outs = r.settings.get("outputs")
    assert outs[0]["display"] == "EPSON" and outs[0]["mode"] == "fullscreen" and outs[1]["name"] == "wall"


def test_a_screen_another_output_window_uses_is_refused(rig):
    r = rig([LAPTOP, BEAMER])
    r.win.taken = lambda: [BEAMER]
    with pytest.raises(ValueError, match="another output"):
        r.do(op="try", display=1)


def test_a_wall_scan_keeps_its_window(rig):
    r = rig([LAPTOP, BEAMER])
    r.placer._busy = lambda: True
    with pytest.raises(ValueError, match="scan"):
        r.do(op="try", display=1)
    assert r.g.pos == (100, 90)


def test_only_a_window_that_shows_the_panel_says_where_the_panel_is():
    """Any program can be in front while the page opens; a wrong guess would warn about the wrong screen."""
    title = (ROOT / "stage" / "panel" / "index.html").read_text("utf-8").split("<title>")[1].split("</title>")[0]
    assert P.shows_the_panel(title + " - Google Chrome") and P.shows_the_panel(title + " \u2014 Mozilla Firefox")
    for other in ("", "Stage output", "Movie player", "EntheoLoom setup"):
        assert not P.shows_the_panel(other)


def test_two_projectors_and_screens_of_the_same_make_are_told_apart(rig):
    r = rig([LAPTOP, TWIN])
    r.do(op="try", display=1)
    r.do(op="keep")
    assert r.full_on(TWIN) and r.state["on"] == 1
    # the next start: the remembered number decides between screens that look the same
    plan = app.plan_window(app.parse_args([]), dict(monitor=r.settings.get("monitor")), [LAPTOP, TWIN])
    assert plan["monitor"] == 1
    # the projector is unplugged: the picture must not jump over the panel on the laptop
    r.g.plug([LAPTOP])
    r.win.service()
    assert r.g.attr["iconified"] and not r.g.attr["floating"]
    r.g.plug([LAPTOP, TWIN])
    r.win.service()
    assert r.full_on(TWIN) and not r.g.attr["iconified"]


def test_the_remembered_number_never_overrules_the_name():
    rem = dict(index=1, name="EPSON", w=1280, h=800)
    moved = ("EPSON", 1280, 800, 3840, 0)
    assert app.plan_window(app.parse_args([]), dict(monitor=rem), [LAPTOP, TWIN, moved])["monitor"] == 2


def test_the_screen_goes_away_during_a_trial(rig):
    r = rig([LAPTOP, BEAMER])
    r.do(op="try", display=1)
    r.g.plug([LAPTOP])
    r.win.service()
    r.placer.service()
    assert len(r.state["displays"]) == 1
    r.t = P.TRY_S + 1
    r.placer.service()
    assert not r.g.attr["iconified"] and r.g.pos == (100, 90) and r.state["on"] is None


def test_a_window_with_no_screen_of_its_own_ignores_screen_changes(rig):
    r = rig([LAPTOP, BEAMER])
    r.do(op="try", display=1)
    r.do(op="back")
    r.g.plug([LAPTOP])
    r.win.service()
    assert r.g.pos == (100, 90) and not r.g.attr["iconified"]


def test_numbers_on_the_screens_one_at_a_time_and_only_when_asked(rig):
    r = rig([LAPTOP, BEAMER])
    r.placer.service()
    assert r.spawned == []
    r.do(op="identify")
    r.do(op="identify")
    assert len(r.spawned) == 1 and r.state["identifying"]
    r.proc.code = 0
    r.placer.service()
    assert not r.state["identifying"]
    r.do(op="identify")
    assert len(r.spawned) == 2


def test_blackout_is_black_on_every_screen_so_no_numbers(rig):
    r = rig([LAPTOP, BEAMER])
    dark = [False]
    r.placer._dark = lambda: dark[0]
    r.do(op="identify")
    ended = []
    r.proc.kill = lambda: ended.append(1)
    r.placer.service()
    assert not ended and r.state["identifying"]
    dark[0] = True                                                 # BLACKOUT while the numbers are up: they go at once
    r.placer.service()
    assert ended == [1] and not r.state["identifying"]
    with pytest.raises(ValueError, match="BLACKOUT"):
        r.do(op="identify")
    assert len(r.spawned) == 1
    dark[0] = False
    r.do(op="identify")
    assert len(r.spawned) == 2


def test_the_app_tells_it_about_blackout():
    import types
    eng = types.SimpleNamespace(outputs=types.SimpleNamespace(), settings=None, on=False)
    eng.safety_state = lambda: dict(blackout=eng.on)
    win = types.SimpleNamespace(place=None, displays=lambda: [LAPTOP], on_displays=lambda fn: None)
    placer = app.make_placer(win, eng, types.SimpleNamespace())
    assert placer._dark() is False
    eng.on = True
    assert placer._dark() is True


def test_numbers_that_cannot_be_shown_are_said(rig):
    r = rig([LAPTOP, BEAMER])
    r.placer._spawn = lambda: (_ for _ in ()).throw(OSError("no"))
    with pytest.raises(ValueError, match="numbers"):
        r.do(op="identify")


# ------------------------------------------------------------------ the numbers themselves (stage.identify), no window

def test_every_digit_has_its_own_shape():
    shapes = {n: tuple(identify.digit_bars(n, 300, 300)) for n in range(10)}
    assert len(set(shapes.values())) == 10
    for bars in shapes.values():
        for x, y, w, h in bars:
            assert w > 0 and h > 0 and 0 <= x and 0 <= y and x + w <= 300 and y + h <= 300


def test_the_number_window_sits_in_the_middle_of_its_own_screen():
    for m in (LAPTOP, BEAMER, ("tiny", 320, 200, -320, 10)):
        x, y, w, h = identify.place_of(m)
        assert m[3] <= x and x + w <= m[3] + m[1] and m[4] <= y and y + h <= m[4] + m[2]


def test_choosing_a_screen_does_not_pause_the_full_show():
    from stage.engine import PILOT_NOT_OPERATOR
    assert "output_place" in PILOT_NOT_OPERATOR
