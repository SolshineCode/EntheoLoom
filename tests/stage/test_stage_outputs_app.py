"""stage.extra_outputs and its wiring in stage.app: extra output windows opened from the `outputs` setting and kept in
step live, drawn after the main window, parked per window, keys and help in every window; and a real in-process run
with two HIDDEN windows (never shown, never focused)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage import app  # noqa: E402
from stage import extra_outputs as XO  # noqa: E402
from stage.mapping import multiout as M  # noqa: E402
from stage.mapping import outputs as O  # noqa: E402

LAPTOP = ("Built-in", 1920, 1200, 0, 0)
TWIN_A = ("BenQ MW632ST", 1280, 800, 1920, 0)
TWIN_B = ("BenQ MW632ST", 1280, 800, 3200, 0)


# ------------------------------------------------------------------ fakes

class FakeGlfw:
    FLOATING = 1

    def __init__(self, monitors):
        self.monitors, self.calls, self.cb, self.current = list(monitors), [], None, None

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

    def make_context_current(self, win):
        self.current = win
        self.calls.append(("current", win))

    def __getattr__(self, name):
        return lambda *a: self.calls.append((name,) + a)


class FakeView:
    def __init__(self, k):
        self.k, self.draws, self.released = k, 0, False

    def draw(self, target, fw, fh, dt):
        self.draws += 1
        return "stretch"

    def release(self):
        self.released = True


class FakeGW:
    def __init__(self, k, size=(640, 400)):
        self.win, self.fb, self.swaps, self.closed = f"win{k}", size, 0, False
        self.help = app.HelpState()

        class Ctx:
            screen = object()
        self.ctx = Ctx()

    def framebuffer_size(self):
        return self.fb

    def swap(self):
        self.swaps += 1

    def close(self):
        self.closed = True

    def on_key_commands(self, submit, deck_info=None):
        self.submit = submit


class FakeOpener:
    def __init__(self, fail=()):
        self.opened, self.closed, self.fail = [], [], set(fail)

    def open(self, k, spec, plan, store, owner):
        if k in self.fail:
            raise RuntimeError("no more windows")
        self.opened.append((k, spec["name"], plan))
        return FakeGW(k), FakeView(k)

    def close(self, x):
        self.closed.append(x.k)
        x.view.release()
        x.gw.close()


class FakeMO:
    def __init__(self, store):
        self.store, self.extra_outputs, self.fence = store, [], None

    def take_fence(self):
        f, self.fence = self.fence, None
        return f


class FakeMain:
    win = "main"
    mode = dict(fullscreen=False)
    remembered = None

    def framebuffer_size(self):
        return (1280, 720)


class FakeSettings:
    def __init__(self, data=None):
        self.data = dict(data or {})

    def get(self, k, default=None):
        v = self.data.get(k)
        return default if v is None else json.loads(json.dumps(v))

    def update(self, **kw):
        self.data.update({k: (M.clean_outputs(v) if k == "outputs" else v) for k, v in kw.items()})
        return True


def manager(outputs=None, monitors=(LAPTOP,), fail=(), hidden=False, painter=None):
    g = FakeGlfw(monitors)
    store = O.MappingStore(None)

    class Pipe:
        mapping = FakeMO(store)
    oc = M.OutputsControl(FakeSettings(dict(outputs=outputs) if outputs else {}), store)
    hooks = []
    lines = []
    ex = XO.ExtraOutputs(g, FakeMain(), Pipe(), oc, opener=FakeOpener(fail), hidden=hidden, log=lines.append,
                         submit=lambda c: None, painter=painter, on_monitors=hooks.append)
    return ex, g, oc, store, hooks, lines


# ------------------------------------------------------------------ the manager

def test_one_output_opens_nothing_and_changes_nothing():
    ex, g, oc, store, _, _ = manager()
    ex.tick()
    assert ex.windows == {} and not ex.active and ex.opener.opened == []
    assert oc.live is True, "the app tells the engine that output changes are live"
    assert [w["index"] for w in oc.windows] == [0]


def test_windows_follow_the_setting_live():
    ex, g, oc, store, _, lines = manager([dict(name="main"), dict(name="right", mode="windowed")])
    ex.tick()
    assert list(ex.windows) == [1] and ex.mo.extra_outputs == [1] and store.output(1).name == "right"
    assert any("output 2 (right) opened" in l for l in lines)
    n = oc.command(dict(cmd="output_add", name="third"))
    assert n["effect"] == "live"
    ex.tick()
    assert list(ex.windows) == [1, 2] and ex.mo.extra_outputs == [1, 2]
    oc.command(dict(cmd="output_set", index=1, size=[800, 600]))
    ex.tick()
    assert ex.opener.closed == [1] and ex.opener.opened[-1][0] == 1, "a changed output is reopened"
    assert ex.opener.opened[-1][2]["size"] == (800, 600)
    oc.command(dict(cmd="output_remove", index=2))
    ex.tick()
    assert list(ex.windows) == [1] and 2 in ex.opener.closed
    rows = oc.packet()["windows"]
    assert [r["index"] for r in rows] == [0, 1] and rows[1]["open"] is True
    ex.close()
    assert ex.windows == {} and ex.mo.extra_outputs == []


def test_a_window_that_cannot_open_is_logged_and_the_show_goes_on():
    ex, g, oc, store, _, lines = manager([dict(name="main"), dict(name="b")], fail={1})
    ex.tick()
    assert ex.windows == {} and any("could not open its window" in l for l in lines)
    assert oc.packet()["windows"][1]["open"] is False


def test_frame_draws_every_visible_extra_and_gives_the_context_back_to_the_main_window():
    ex, g, oc, store, _, _ = manager([dict(name="main"), dict(name="b"), dict(name="c")])
    ex.tick()
    ex.windows[2].gw.fb = (0, 0)                                        # minimised / parked: nothing drawn
    g.calls.clear()
    ex.frame(1 / 60)
    assert ex.windows[1].view.draws == 1 and ex.windows[1].gw.swaps == 1
    assert ex.windows[2].view.draws == 0 and ex.windows[2].gw.swaps == 0 and ex.windows[2].path == "skip"
    assert g.current == "main", "the main window's context is current again"
    sizes = {w["window"]: w["size"] for w in store.packet()["windows"]}
    assert sizes[1] == [640, 400] and sizes[2] is None


def test_help_shows_in_the_window_where_h_was_pressed():
    drawn = []

    class Painter:
        def __init__(self, ctx):
            self.ctx = ctx

        def draw(self, fw, fh, key, make):
            drawn.append(self.ctx)

        def release(self):
            pass
    ex, g, oc, store, _, _ = manager([dict(name="main"), dict(name="b"), dict(name="c")], painter=Painter)
    ex.tick()
    ex.windows[2].gw.help.press()
    ex.frame(1 / 60)
    assert drawn == [ex.windows[2].gw.ctx]


def test_each_full_screen_extra_parks_on_its_own(monkeypatch):
    outs = [dict(name="main"), dict(name="a", display="BenQ MW632ST", mode="fullscreen"),
            dict(name="b", display="BenQ MW632ST", mode="fullscreen")]
    ex, g, oc, store, hooks, lines = manager(outs, monitors=(LAPTOP, TWIN_A, TWIN_B))
    ex.tick()
    assert [p[2]["pos"] for p in ex.opener.opened] == [(1920, 0), (3200, 0)], "two projectors of one model: one each"
    g.calls.clear()
    g.monitors = [LAPTOP, TWIN_A]
    hooks[0]()
    ex.service()
    assert ("iconify_window", "win2") in g.calls and ("iconify_window", "win1") not in g.calls
    assert ex.windows[2].parking.parked and not ex.windows[1].parking.parked
    ex.tick()
    assert oc.packet()["windows"][2]["parked"] is True
    g.calls.clear()
    g.monitors = [LAPTOP, TWIN_A, TWIN_B]
    hooks[0]()
    ex.service()
    assert ("restore_window", "win2") in g.calls and ("set_window_pos", "win2", 3200, 0) in g.calls
    assert not any(c[1:2] == ("win1",) for c in g.calls if c[0] != "current")
    assert sum("display was unplugged" in l for l in lines) == 1 and sum("display is back" in l for l in lines) == 1


def test_an_extra_whose_display_is_missing_opens_parked_and_never_touches_a_hidden_run():
    outs = [dict(name="main"), dict(name="b", display="Epson", mode="fullscreen")]
    ex, g, oc, store, hooks, _ = manager(outs, monitors=(LAPTOP,))
    ex.tick()
    assert ex.opener.opened[0][2]["parked"] is True
    ex2, g2, *_ = manager(outs, monitors=(LAPTOP,), hidden=True)
    ex2.tick()
    assert ex2.opener.opened[0][2]["fullscreen"] is False and ex2.windows[1].parking is None


# ------------------------------------------------------------------ app helpers

def test_program_size_comes_from_the_command_line_then_the_setting():
    assert app.program_size(app.parse_args([]), None) == (1280, 720)
    assert app.program_size(app.parse_args([]), [2560, 720]) == (2560, 720)
    assert app.program_size(app.parse_args(["--program-size", "1920x1080"]), [2560, 720]) == (1920, 1080)
    assert app.program_size(app.parse_args(["--program-size=1920x1080"]), [2560, 720]) == (1920, 1080)


def test_osc_in_flag():
    assert app.parse_args([]).osc_in is None and app.parse_args(["--osc-in", "9000"]).osc_in == 9000


def args_of(*a):
    return app.parse_args(list(a))


def test_plan_window_takes_output_1_from_the_outputs_setting():
    infos = [LAPTOP, TWIN_A]
    full = dict(output=dict(name="main", display=1, mode="fullscreen", size=None))
    assert app.plan_window(args_of(), full, infos)["monitor"] == 1
    assert app.plan_window(args_of("--monitor", "0"), full, infos)["monitor"] == 0, "the command line wins"
    assert app.plan_window(args_of("--windowed"), full, infos)["monitor"] is None
    gone = app.plan_window(args_of(), dict(output=dict(name="main", display="Nope", mode="fullscreen", size=None)), infos)
    assert gone["monitor"] is None and "not connected" in gone["note"]
    win = app.plan_window(args_of(), dict(output=dict(name="main", display=1, mode="windowed", size=[800, 600])), infos)
    assert win == dict(monitor=None, size=(800, 600), pos=(1980, 60), note=None)
    assert app.plan_window(args_of("--hidden"), full, infos)["monitor"] is None


def test_the_monitor_callback_is_shared_by_every_window():
    g = FakeGlfw([LAPTOP, TWIN_A])
    seen = []
    w = app.GlfwWindow(g, "win", None, "gpu", app.output_mode(app.parse_args(["--monitor", "1"])), TWIN_A[:3])
    app.on_monitors(g, lambda: seen.append(1))
    g.cb(None, 0)
    assert w._check and seen == [1]
    w.owns_glfw = False
    w.close()
    assert ("terminate",) not in g.calls, "an extra window leaves glfw running"


# ------------------------------------------------------------------ real GL: two hidden windows through the whole program

def test_two_hidden_output_windows_through_the_whole_program(tmp_path, monkeypatch):
    """The whole program in this process with the outputs setting holding two outputs (both hidden, never shown). The
    compositor's render is wrapped to paint the program picture red on the left half and green on the right; after a
    span command, the main window shows red and the extra window green. Keys pressed in the extra window reach the
    engine; F freezes every window; output_add opens a third hidden window live and output_remove closes it."""
    pytest.importorskip("glfw")
    pytest.importorskip("stage.render")
    from stage import engine as se
    lib = tmp_path / "library"
    (lib / "clips").mkdir(parents=True)
    state = tmp_path / "state"
    state.mkdir()
    (state / "settings.json").write_text(json.dumps(dict(outputs=[dict(name="main"), dict(name="right")])))
    made = {}

    class E(se.Engine):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made["engine"] = self
    monkeypatch.setattr(app, "Engine", E)

    class Script(app.GlfwBackend):
        def __init__(self):
            self.n, self.notes, self.renders = 0, {}, 0

        def make_pipeline(self, window, args, resolve_path):
            pipe = super().make_pipeline(window, args, resolve_path)
            real = pipe.comp.render
            ctx = window.ctx

            def render(plan, target, dt=None):
                real(plan, target, dt=dt)
                self.renders += 1
                if target is not None and target.size == (1280, 720):          # the program target
                    w, h = target.size
                    target.use()
                    ctx.scissor = (0, 0, w // 2, h)
                    ctx.clear(1.0, 0.0, 0.0)
                    ctx.scissor = (w // 2, 0, w - w // 2, h)
                    ctx.clear(0.0, 1.0, 0.0)
                    ctx.scissor = None
            pipe.comp.render = render
            self.window, self.pipe = window, pipe
            real_poll = window.poll

            def poll(wait=None):
                real_poll(wait)
                self.n += 1
                self.script()
            window.poll = poll
            return pipe

        def px(self, ctx, glfw, win):
            glfw.make_context_current(win)
            v = tuple(ctx.screen.read(viewport=(20, 20, 1, 1), components=3))
            glfw.make_context_current(self.window.win)
            return v

        def script(self):
            eng, ex, n = made["engine"], self.pipe.extras, self.n
            g = self.window.glfw
            if n == 3:
                self.notes["opened"] = sorted(ex.windows)
                eng.submit(dict(cmd="output_span", overlap=0, program_size=None))
            if n == 10:
                x = ex.windows[1]
                self.notes["main_px"] = self.px(self.window.ctx, g, self.window.win)
                self.notes["extra_px"] = self.px(x.gw.ctx, g, x.gw.win)
                self.notes["visible"] = (g.get_window_attrib(self.window.win, g.VISIBLE), g.get_window_attrib(x.gw.win, g.VISIBLE))
                self.notes["ops"] = eng.live()["operator_commands"]
                x.gw.handle_key(g.KEY_F, g.PRESS, 0)                            # F in the extra window: freeze all
                x.gw.handle_key(g.KEY_H, g.PRESS, 0)
            if n == 14:
                self.notes["frozen"] = (eng.live()["safety"]["frozen"], self.renders, eng.live()["operator_commands"])
                self.notes["help"] = (self.window.help.visible, ex.windows[1].gw.help.visible)
            if n == 20:
                self.notes["held"] = self.renders
                self.notes["extra_held_px"] = self.px(ex.windows[1].gw.ctx, g, ex.windows[1].gw.win)
                eng.submit(dict(cmd="freeze", op="off"))
                eng.submit(dict(cmd="output_add", name="third"))
            if n == 26:
                self.notes["three"] = (sorted(ex.windows), eng.live()["outputs"]["notice"]["effect"])
                self.notes["packet"] = eng.live()["outputs"]["windows"]
                eng.submit(dict(cmd="output_remove", index=2))
            if n == 30:
                self.notes["after_remove"] = sorted(ex.windows)
                self.notes["errors"] = list(eng.live()["errors"])
    backend = Script()
    args = app.parse_args(["--library", str(lib), "--state", str(state), "--hidden", "--lean", "off", "--frames", "34",
                           "--no-audio", "--no-browser", "--port", "0", "--no-midi"])
    code = app.run(args, backend)
    n = backend.notes
    if code != 0 and not can_open_hidden_window():
        pytest.skip("no OpenGL window can be opened here")
    assert code == 0 and "opened" in n, "the program failed although a hidden window can be opened here"
    assert n["opened"] == [1]
    assert n["visible"] == (0, 0), "both windows hidden"
    assert n["main_px"][0] > 200 and n["main_px"][1] < 30, "main window: the left half of the program (red)"
    assert n["extra_px"][1] > 200 and n["extra_px"][0] < 30, "extra window: the right half (green)"
    assert n["frozen"][0] is True and n["frozen"][2] == n["ops"] + 1, "F in the extra window was one engine command"
    assert n["held"] == n["frozen"][1], "frozen: the compositor did not run"
    assert n["extra_held_px"][1] > 200, "the extra window keeps showing the held program"
    assert n["help"] == (False, True), "H shows the key list in the window where it was pressed"
    assert n["three"] == ([1, 2], "live") and len(n["packet"]) == 3 and n["packet"][2]["open"] is True
    assert n["after_remove"] == [1]
    assert [e for e in n["errors"] if e["cmd"] not in ("audio",)] == []


def can_open_hidden_window():
    """True when this machine can open a hidden OpenGL 3.3 window (the only reason a real-window test may skip)."""
    try:
        import glfw
        if not glfw.init():
            return False
        glfw.default_window_hints()
        for h, v in ((glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3), (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE),
                     (glfw.OPENGL_FORWARD_COMPAT, True), (glfw.VISIBLE, False), (glfw.FOCUSED, False)):
            glfw.window_hint(h, v)
        w = glfw.create_window(64, 64, "probe", None, None)
        if not w:
            return False
        glfw.destroy_window(w)
        glfw.terminate()
        return True
    except Exception:
        return False
