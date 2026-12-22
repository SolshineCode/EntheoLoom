"""The lights in the program: the engine's command and safety states, the settings file, the flag, and the picture's sample
on a real (hidden) GL context. No packet leaves this computer: every target is 127.0.0.1."""
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from stage import app  # noqa: E402
from stage.engine import Engine  # noqa: E402
from stage.lights import LightsControl, protocol as X  # noqa: E402
from stage.lights.look import GRID  # noqa: E402


@pytest.fixture
def eng(tmp_path):
    e = Engine(tmp_path / "library", tmp_path / "state")
    e.attach_lights(LightsControl(e.settings, submit=e.submit))
    yield e
    e.close()


def run(e, cmds=(), frames=2):
    for c in cmds:
        e.submit(c)
    for _ in range(frames):
        e.frame(1 / 60)
    return e.live()


def until(fn, seconds=4.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.02)
    return False


def test_flag_and_default():
    assert app.parse_args([]).lights is None and app.parse_args(["--lights", "off"]).lights == "off"


def test_without_lights_attached_nothing_breaks(tmp_path):
    e = Engine(tmp_path / "library", tmp_path / "state")
    live = run(e, [dict(cmd="lights", op="blackout")])
    assert live["lights"] is None and any(x["cmd"] == "lights" for x in live["errors"])
    e.close()


def test_command_live_packet_and_settings_file(eng, tmp_path):
    live = run(eng, [dict(cmd="lights", op="add", type="rgb", count=2), dict(cmd="lights", op="add", type="nope")])
    assert live["lights"]["fixtures"] == 2 and live["lights"]["on"] is False
    assert [x["error"] for x in live["errors"] if x["cmd"] == "lights"][0].startswith("lights: type")
    eng.close()
    e = Engine(tmp_path / "library", tmp_path / "state")
    assert len(e.settings.get("lights")["fixtures"]) == 2
    e.close()


def test_the_shows_blackout_freeze_and_master_reach_the_fixtures(eng):
    lt = eng.lights
    run(eng, [dict(cmd="lights", op="add", type="dimmer", follow="colour", smooth_ms=0)])

    def shows(v):
        def ok():
            lt.watch()
            eng.frame(1 / 60)
            p = lt.preview()["fixtures"]
            return bool(p) and p[0]["dmx"][0] == v
        return until(ok)
    assert shows(255)
    run(eng, [dict(cmd="set", path="comp/master", value=0.5)])
    assert shows(round(255 * 0.5 ** 2.2))
    run(eng, [dict(cmd="blackout", op="on")])
    assert shows(0)
    run(eng, [dict(cmd="blackout", op="off"), dict(cmd="set", path="comp/master", value=1.0)])
    assert shows(255)
    run(eng, [dict(cmd="freeze", op="on")])
    time.sleep(0.1)
    run(eng, [dict(cmd="set", path="comp/master", value=0.2)])
    time.sleep(0.2)
    assert shows(255)


def test_a_dial_moves_a_light(eng):
    by = dict(kind="macro", index=2, mode="scale", depth=1.0)
    run(eng, [dict(cmd="lights", op="add", type="dimmer", follow="colour", smooth_ms=0, by=by), dict(cmd="set", path="comp/macro2", value=1.0)])

    def lit():
        eng.lights.watch()
        eng.frame(1 / 60)
        p = eng.lights.preview()["fixtures"]
        return bool(p) and p[0]["dmx"][0] == 255
    assert "comp/macro2" in eng.live()["values"] and until(lit)


def test_a_desk_moves_the_master_through_the_queue(eng):
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    run(eng, [dict(cmd="lights", op="input", enabled=True, port=port, maps=[dict(channel=1, to="comp/master")])])
    assert eng.live()["lights"]["input"]["listening"], eng.live()["lights"]
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.sendto(X.artdmx(1, bytes([255, 0]), 1), ("127.0.0.1", port))
    s.sendto(X.artdmx(1, bytes([51, 0]), 2), ("127.0.0.1", port))
    s.close()

    def moved():
        eng.frame(1 / 60)
        return abs(eng.comp.bank.base("master") - 0.2) < 1e-3
    assert until(moved)


# ---------------------------------------------------------------- the picture's sample, on a real context
@pytest.fixture(scope="module")
def ctx():
    glfw = pytest.importorskip("glfw")
    moderngl = pytest.importorskip("moderngl")
    if not glfw.init():
        pytest.skip("no window system")
    glfw.window_hint(glfw.VISIBLE, False)
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    win = glfw.create_window(64, 64, "lights", None, None)
    if not win:
        pytest.skip("no GL context")
    glfw.make_context_current(win)
    yield moderngl.create_context()
    glfw.destroy_window(win)


class Lights:
    rate, want, grid = 1000, True, None

    def wants_picture(self):
        return self.want

    def push_grid(self, g):
        self.grid = g


def test_the_sample_is_the_average_in_linear_light_top_row_first(ctx):
    from stage.render.lightsample import PASS, LightSampler
    lt, asked = Lights(), []
    pic = np.zeros((PASS[1], PASS[0], 4), np.uint8)
    pic[:PASS[1] // 2, :, 0] = 255                                 # the TOP half red ...
    pic[PASS[1] // 2:, ::2, 2] = 255                               # ... and every second column of the bottom half blue
    tex = ctx.texture(PASS, 4, pic[::-1].tobytes())
    src = ctx.framebuffer([tex])

    def draw(fbo, size, master=None):
        asked.append((size, master))
        ctx.copy_framebuffer(fbo, src)
    target = ctx.framebuffer([ctx.texture((8, 8), 4)])
    s = LightSampler(ctx, lt)
    lt.want = False
    s.step((draw, (1, 1)), 0.1, target)
    assert not asked and s._gl is None                             # nobody follows the picture: no GL work, no objects
    lt.want = True
    for _ in range(20):
        s.step((draw, (1, 1)), 0.1, target)
        ctx.finish()
    assert asked[0] == (PASS, 1.0)                                 # before the master
    assert lt.grid.shape == (GRID[1], GRID[0], 3)
    assert np.allclose(lt.grid[2], [1, 0, 0], atol=0.01)
    assert np.allclose(lt.grid[-3], [0, 0, 0.5], atol=0.01)        # half the pixels lit is half the light, not a quarter
    s.release()
