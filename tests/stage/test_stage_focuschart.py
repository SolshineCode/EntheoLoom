"""stage/focuschart.py: the chart to focus a projector's lens by. The rules, the picture, the real windows (hidden OpenGL), and the panel."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from stage import focuschart as fc

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_stage_engine import env, run  # noqa: E402,F401
from test_stage_panel_static import browser, fresh, open_panel, sent, wait_for  # noqa: E402,F401


def test_on_off_per_output_and_kind():
    f = fc.FocusChart()
    assert f.packet()["on"] is False and f.kind(0) is None
    f.command(dict(cmd="focus_chart", on=True), 2)
    assert f.kind(0) == f.kind(1) == "bright"
    f.command(dict(cmd="focus_chart", on=False, output=0), 2)
    assert f.kind(0) is None and f.packet() == dict(on=True, outputs=[1], kind="bright", kinds=list(fc.KINDS), error="")
    f.command(dict(cmd="focus_chart", on=True, output=1, kind="dim"), 2)
    f.command(dict(cmd="focus_chart", on=True, output=1), 2)
    assert f.kind(1) == "dim"                                      # the kind stays until another is asked for
    f.command(dict(cmd="focus_chart", on=False), 2)                # one press: off everywhere
    assert f.packet()["on"] is False


@pytest.mark.parametrize("bad", [dict(), dict(on=1), dict(on=True, output=2), dict(on=True, output=-1), dict(on=True, output=True), dict(on=True, kind="pink"), dict(on=True, extra=1)])
def test_a_wrong_command_changes_nothing(bad):
    f = fc.FocusChart()
    with pytest.raises(ValueError):
        f.command(dict(cmd="focus_chart", **bad), 2)
    assert f.packet()["on"] is False


@pytest.mark.parametrize("size", [(1920, 1080), (1280, 800), (854, 480), (3840, 2160), (1080, 1920)])
@pytest.mark.parametrize("kind", fc.KINDS)
def test_the_chart_fills_the_output_and_its_border_is_the_outermost_pixel(size, kind):
    im = np.asarray(fc.chart(*size, kind))
    assert im.shape == (size[1], size[0], 3)
    ink, back = im[0, 0], im[int(size[1] * 0.4), 6]
    assert np.abs(ink.astype(int) - back).max() > 80
    for edge in (im[0], im[-1], im[:, 0], im[:, -1]):
        assert (edge == ink).all()
    if kind == "dim":
        assert im.max() <= 100
    if kind == "inverted":
        assert im.mean() > 200
    if kind in ("bright", "dim"):
        assert im.mean() < 40                                      # mostly dark: it does not light up the room


def test_the_fine_lines_are_single_pixels():
    im = np.asarray(fc.chart(1920, 1080))[:, :, 0]
    x0, y = int(1920 * 0.17 - 34), int(1080 * 0.53) - 60 + 20
    assert list(im[y, x0:x0 + 12] > 128) == [True, False] * 6


def test_making_the_picture_never_makes_the_caller_wait(monkeypatch):
    said = []
    c = fc.Charts(said.append)
    slow = fc.chart
    monkeypatch.setattr(fc, "chart", lambda *a: (time.sleep(0.3), slow(*a))[1])
    t = time.perf_counter()
    assert c.get(320, 180, "bright") is None
    assert time.perf_counter() - t < 0.1
    assert wait_for(lambda: c.get(320, 180, "bright") is not None)
    monkeypatch.setattr(fc, "chart", lambda *a: 1 / 0)
    assert c.get(64, 64, "dim") is None
    assert wait_for(lambda: said) and "focus chart" in said[0]
    assert c.get(64, 64, "dim") is None                            # not asked again and again


def test_the_engine_keeps_it_out_of_the_show(env):  # noqa: F811
    ops = env._pilot_ops
    env.submit(dict(cmd="focus_chart", on=True, kind="grid"), source="panel")
    run(env, 2)
    assert env.live()["focus_chart"]["on"] is True and env.focus.kind(0) == "grid"
    assert env.mapping.focus is env.focus                           # what the extra windows look at
    assert env._pilot_ops == ops, "it does not pause the Full show"
    assert "focus" not in str(env.settings.get("focus_chart") or "")
    env.submit(dict(cmd="focus_chart", on=True, output=9), source="panel")
    run(env, 2)
    assert any(e["cmd"] == "focus_chart" for e in env.live()["errors"])


def test_an_ai_cannot_put_it_up():
    from stage.assistant import COMMANDS
    assert COMMANDS["focus_chart"]["allow"] is False and COMMANDS["go"]["allow"] is True


def test_it_is_drawn_pixel_for_pixel():
    moderngl = pytest.importorskip("moderngl")
    try:
        ctx = moderngl.create_standalone_context()
    except Exception as ex:
        pytest.skip(f"no OpenGL here: {ex}")
    try:
        fbo = ctx.simple_framebuffer((640, 360), 4)
        fbo.use()
        fbo.clear(1.0, 0.0, 0.0, 1.0)
        f = fc.FocusChart()
        p = fc.FocusPainter(ctx, f.charts)
        assert wait_for(lambda: p.draw(fbo, 640, 360, "bright"))
        got = np.frombuffer(fbo.read(components=3, alignment=1), np.uint8).reshape(360, 640, 3)[::-1]
        assert (got == np.asarray(fc.chart(640, 360))).all()
        p.release()
    finally:
        ctx.release()


def test_through_the_whole_program_on_one_output_under_a_blackout_and_off(tmp_path, monkeypatch):
    """Two hidden output windows: the chart is on the second only, BLACKOUT covers it, and one press takes it off."""
    pytest.importorskip("glfw")
    pytest.importorskip("stage.render")
    import json

    from stage import app
    from stage import engine as se
    from test_stage_outputs_app import can_open_hidden_window
    (tmp_path / "library" / "clips").mkdir(parents=True)
    state = tmp_path / "state"
    state.mkdir()
    (state / "settings.json").write_text(json.dumps(dict(outputs=[dict(name="main"), dict(name="right")])))
    made, seen = {}, {}

    class E(se.Engine):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made["engine"] = self
    monkeypatch.setattr(app, "Engine", E)

    class Script(app.GlfwBackend):
        n = 0

        def make_pipeline(self, window, args, resolve_path):
            pipe, real = super().make_pipeline(window, args, resolve_path), window.poll

            def corner(gw):
                window.glfw.make_context_current(gw.win)
                v = tuple(gw.ctx.screen.read(viewport=(0, 0, 1, 1), components=3))
                window.glfw.make_context_current(window.win)
                return v

            def poll(wait=None):
                real(wait)
                self.n += 1
                eng, extra = made["engine"], pipe.extras.windows.get(1)
                at = {5: dict(cmd="focus_chart", on=True, output=1), 90: dict(cmd="blackout", op="on"), 110: dict(cmd="blackout", op="off"),
                      130: dict(cmd="focus_chart", on=False)}.get(self.n)
                name = {89: "on", 109: "dark", 129: "back", 149: "off"}.get(self.n)
                if name:
                    seen[name] = (corner(window), corner(extra.gw), eng.live()["focus_chart"]["outputs"])
                if at:
                    eng.submit(at)
            window.poll = poll
            return pipe
    code = app.run(app.parse_args(["--library", str(tmp_path / "library"), "--state", str(state), "--hidden", "--lean", "off", "--frames", "155", "--no-audio",
                                   "--no-browser", "--port", "0", "--no-midi"]), Script())
    if code != 0 and not can_open_hidden_window():
        pytest.skip("no OpenGL window can be opened here")
    black, white = (0, 0, 0), (255, 255, 255)
    assert seen == dict(on=(black, white, [1]), dark=(black, black, [1]), back=(black, white, [1]), off=(black, black, [])), seen
    assert "focus" not in (state / "settings.json").read_text()


def test_browser_one_press_in_setup_the_note_on_every_tab_and_off_again(browser, fresh):  # noqa: F811
    d = fresh()
    mock = d["mock"]
    page, bad = open_panel(browser, d["url"], size=(1366, 768))
    note = page.locator('[data-ui="focus.note"]')
    assert note.is_hidden()
    page.locator('#tabs [data-tab="setup"]').click()
    page.locator('.setup-card [data-ui="focus.toggle"]').click()
    assert wait_for(lambda: mock.focus.kind(0) == "bright")
    for tab in ("setup", "mapping", "ai", "stage"):
        page.locator(f'#tabs [data-tab="{tab}"]').click()
        assert note.is_visible(), tab
    page.locator('#tabs [data-tab="mapping"]').click()
    row = page.locator("#mappane .focusrow")
    page.wait_for_function("document.querySelector('#mappane [data-ui=\"focus.toggle\"]').getAttribute('aria-pressed') === 'true'")
    row.get_by_label("Kind of focus chart").select_option("grid")
    assert wait_for(lambda: mock.focus.kind(0) == "grid")
    note.get_by_role("button", name="Switch it off").click()
    assert wait_for(lambda: not mock.focus.packet()["on"])
    note.wait_for(state="hidden")
    assert not bad, bad
    page.close()


def test_phone_has_the_switch(browser, fresh):  # noqa: F811
    d = fresh()
    page = browser.new_page(viewport={"width": 390, "height": 844})
    page.goto(d["url"] + "&phone=1")
    b = page.locator('.phone-root [data-ui="focus.toggle"]')
    b.wait_for(state="attached")
    page.locator(".phone-acc", has=page.locator('[data-ui="focus.toggle"]')).locator("summary").click()
    b.click()
    assert wait_for(lambda: d["mock"].focus.packet()["on"])
    page.wait_for_function("document.querySelector('.phone-root [data-ui=\"focus.toggle\"]').textContent === 'Focus chart OFF'")
    b.click()
    assert wait_for(lambda: not d["mock"].focus.packet()["on"])
    page.close()
