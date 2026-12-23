"""The scan's pictures through Stage's own output window code: exact on the projector, never in the program picture, other
windows dark, the show back afterwards; and a whole scan whose camera photographs the frames Stage really draws."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
moderngl = pytest.importorskip("moderngl")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage.mapping import automap as A, wallscreen as WS  # noqa: E402
from stage.mapping.output_pass import MappingOutput, OutputView  # noqa: E402
from stage.render import Compositor  # noqa: E402
from stage.rig import sim  # noqa: E402
import test_stage_mapping_gl as G  # noqa: E402
from test_stage_mapping_gl import cache, ctx  # noqa: E402,F401

SIZE = (640, 400)


class Window:
    """Stage's output window, off screen: the store, the compositor and the output pass, drawn by `frame()`."""

    def __init__(self, ctx, cache):
        self.store = G.mstore(size=SIZE)
        self.comp = Compositor(ctx, cache, size=(G.PW, G.PH), resolve_path=lambda cid: None, flash_limit=False)
        self.mo = MappingOutput(ctx, self.store, program_size=(G.PW, G.PH))
        self.fbo = G.window(ctx, SIZE)

    def frame(self):
        self.mo.render(self.comp, G.plan_pat(), self.fbo, *SIZE, 1 / 60)

    def read(self):
        a = np.frombuffer(self.fbo.read(components=3, alignment=1), np.uint8)
        return a.reshape(SIZE[1], SIZE[0], 3)[::-1]

    def until(self, cond, seconds=8.0):
        end = time.time() + seconds
        while not cond() and time.time() < end:
            self.frame()
            time.sleep(0.004)
        assert cond()

    def close(self):
        for o in (self.mo, self.comp, self.fbo):
            o.release()


@pytest.fixture
def win(ctx, cache):
    w = Window(ctx, cache)
    yield w
    w.close()


def test_a_scan_picture_reaches_every_projector_pixel_exactly_and_the_show_comes_back(win, ctx):
    win.frame()
    show = win.read().copy()
    assert win.mo.painter is None and show.max() > 100
    wall, pic = win.store.wall, np.random.default_rng(0).integers(0, 256, (SIZE[1], SIZE[0]), np.uint8)
    wall.raise_(SIZE)
    n = wall.give(pic, 0.1)
    win.until(lambda: wall.drawn >= n)
    assert np.abs(win.read().astype(int) - pic[..., None]).max() == 0
    rgb = np.random.default_rng(1).integers(0, 256, (SIZE[1], SIZE[0], 3), np.uint8)
    n = wall.give(rgb, 0.1)
    win.until(lambda: wall.drawn >= n)
    assert np.abs(win.read().astype(int) - rgb).max() == 0
    # another projector's window is dark meanwhile, and a blackout darkens this one
    view, other = OutputView(ctx, win.store, win.mo.program_tex, (G.PW, G.PH), index=0), G.window(ctx, SIZE)
    wall.output = 1
    view.draw(other, *SIZE, 1 / 60)
    assert other.read(components=3).count(0) == SIZE[0] * SIZE[1] * 3
    wall.output = 0
    win.store.dark = True
    win.frame()
    assert win.read().max() == 0
    win.store.dark = False
    wall.lower()
    win.until(lambda: win.mo.painter is None)
    win.frame()
    assert np.abs(win.read().astype(int) - show).max() <= 3, "the show again (its dithering differs from frame to frame)"
    view.release()
    other.release()


def test_a_whole_scan_through_stages_window_finds_the_things_and_the_wall_agrees(win, tmp_path, capsys):
    room = sim.Room("objects", projector=SIZE, camera=(640, 360))
    room.truth()
    seen = dict(frame=np.zeros((SIZE[1], SIZE[0]), np.uint8), n=0)
    # the simulated room now shows what Stage's window shows, in real time
    room.display.light = lambda t: (seen["frame"].astype(np.float32) / 255) ** np.float32(room.gamma)
    room._still = (None, None)

    class Cam:
        name, size = "camera on Stage's window", (640, 360)

        def read(self):
            from stage.rig.room import Frame
            time.sleep(1 / 30)
            room.display.history.append(0)                      # nothing is "still": always look again
            return Frame(time.perf_counter(), room.picture(0.0))

        def lock(self):
            return dict(exposure="locked")

        def exposure(self, step):
            return False

        def close(self):
            pass
    auto = A.AutoMap(win.store, tmp_path, devices=lambda wall, size, stopped, camera: (WS.StageDisplay(wall, size, stopped), Cam(), A._Clock()))
    auto.command(dict(cmd="automap", op="scan", agree=True))
    t0, last, jumps = time.time(), None, []
    while auto.running and time.time() - t0 < 240:
        win.frame()
        f = win.read()[..., 0]
        seen["frame"] = f.copy()
        now = (time.perf_counter(), float(f.mean()))
        if last is not None:
            jumps.append(abs(now[1] - last[1]) / max(now[0] - last[0], 1 / 60))
        last = now
    d = json.loads(auto.api()[1])
    assert d["phase"] == "review" and [p["kind"] for p in d["proposals"]] == ["wall", "flat", "flat"], d["words"]
    px, py, lit = room.truth()
    ok = auto.scan["ok"] & lit
    err = float(np.median(np.hypot(auto.scan["px"] - px, auto.scan["py"] - py)[ok]))
    with capsys.disabled():
        print(f"\n  through Stage's window: {time.time() - t0:.0f} s, median error {err:.3f} px, steepest change of the whole picture {max(jumps):.0f} grey levels a second")
    assert err < 0.15 and max(jumps) < 1000, "fades of half a second: no more than 255 / 0.4 s, and some timer noise"
    win.until(lambda: win.mo.painter is None)
    auto.command(dict(cmd="automap", op="apply"))
    win.frame()
    assert len(win.store.output().set.surfaces) == 3 and win.mo.last["mode"] == "mapped"
