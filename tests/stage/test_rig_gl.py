"""stage.rig with a graphics card: the projector window (hidden: nothing appears on a screen), Stage's own output pass as the
picture, and a whole run through the real command in a simulated room."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
moderngl = pytest.importorskip("moderngl")
glfw = pytest.importorskip("glfw")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.rig import devices as D, fit, light as L, night as N, scan as SC, session as SE, sim  # noqa: E402
from stage.rig.capture import Shooter  # noqa: E402
from stage.rig.room import Clock, Stop  # noqa: E402
from stage.rig.stage_picture import StagePicture  # noqa: E402

SCREEN = D.Screen(1, "hidden", 0, 0, 640, 400, 60.0, (640, 400))


@pytest.fixture
def window(monkeypatch):
    there = [SCREEN]
    monkeypatch.setattr(D, "screens", lambda g: list(there))
    try:
        w = D.ProjectorWindow(clock=Clock(), visible=False, screen=SCREEN)
    except Exception as ex:                                    # noqa: BLE001
        pytest.skip(f"no window system: {ex}")
    w.there = there
    yield w
    w.close()


def test_the_window_fades_measures_itself_and_notices_its_display_leaving(window):
    img = np.tile(np.linspace(0, 255, 640).astype(np.uint8), (400, 1))
    img[:100] = 0
    t0, t1 = window.fade(img, 0.4)
    assert 0.4 <= t1 - t0 < 1.5
    window._draw(1.0)
    window.ctx.screen.use()
    window.vao.render(window.gl.TRIANGLE_STRIP, vertices=4)    # the back buffer, before it is swapped away
    got = np.frombuffer(window.ctx.screen.read(components=1, alignment=1), np.uint8).reshape(400, 640)[::-1]
    assert np.abs(got.astype(int) - img).max() <= 1, "every projector pixel shows its own value, the right way up"
    m = window.measure(0.6)
    # how fast is the machine's business (a loaded one gave 4 a second); that it is measured, and adds up, is the code's
    assert m["fps"] > 0 and m["worst_ms"] >= 0.99 * 1000 / m["fps"] and 0 <= m["late"] <= 1, m
    assert StagePicture(window.ctx).draw(fit.store_of(SE.read_json(_warp()), (640, 400)), np.full((720, 1280), 255, np.uint8), (640, 400)).shape == (400, 640, 3)
    window.there.clear()
    with pytest.raises(Stop, match="display is gone"):
        window.fade(img, 0.4)


def _warp():
    import json
    import tempfile

    from stage.mapping import surfaces as S
    p = Path(tempfile.mkdtemp()) / "w.json"
    p.write_text(json.dumps(S.new_surface(1, (640, 400))))
    return p


def test_stages_own_picture_agrees_with_the_plain_one_the_quick_tests_use():
    room = sim.Room("uneven", projector=(640, 400), camera=(640, 360))
    cam = Shooter(L.Light(room.display, room.clock), room.camera, room.clock)
    s = SC.scan(cam)
    st = fit.store_of(fit.grid(s, fit.rectangle(s["ok"]), 8, 8)[0], (640, 400))
    pic = N.grid_card((1280, 720))
    draw = StagePicture()
    try:
        a = draw(st, pic, (640, 400))[..., 0].astype(int)
    finally:
        draw.close()
    b = sim.draw_flat_card(st, pic, (640, 400)).astype(int)
    assert a.shape == b.shape and np.abs(a - b).mean() < 6


def test_the_real_command_runs_a_night_in_a_simulated_room_and_resumes(tmp_path):
    home = str(tmp_path / "s")

    def rig(*a):
        return subprocess.run([sys.executable, "-m", "stage.rig", *a, "--session", home], cwd=ROOT, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    s = SE.Session(home)
    s.add("scan")
    s.add("flatten", dict(cols=6, rows=6))
    p = rig("run", "--sim", "uneven", "--sim-small", "--hours", "1")
    assert p.returncode == 0 and "NOBODY HAS LOOKED AT IT" in p.stdout, p.stdout + p.stderr + (tmp_path / "s" / "worker.txt").read_text()
    first = {r["number"]: r["metrics"] for r in s.runs()}
    assert first[2]["placed"] < 0.5
    assert rig("review", "2", "keep", "lines are straight in grid.jpg").returncode == 0
    s.add("scan")
    p = rig("run", "--sim", "uneven", "--sim-small", "--hours", "1")
    assert "looked at and kept" in p.stdout and len(s.runs()) == 3
    assert {r["number"]: r["metrics"] for r in s.runs() if r["number"] < 3} == first, "finished work is not touched"
