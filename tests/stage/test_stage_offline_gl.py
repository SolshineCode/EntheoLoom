"""stage.offline on a real standalone OpenGL context (skipped when none can be made): a real Engine on the fixed-step
clock, rendered by GLRenderer. The same show gives the same frames on a fast and a slow run, a moving picture never
repeats a frame, and the flash limiter follows the engine's setting (off in a fresh state)."""
import time

import numpy as np
import pytest

from stage import engine as se
from stage import offline as off


class Frames:
    def __init__(self):
        self.frames = []

    def write(self, f):
        self.frames.append(f)


def _render(tmp_path, seconds, pause=0.0):
    c = off.FixedStepClock(30)
    try:
        r = off.GLRenderer(tmp_path, (160, 90), c)
    except Exception as ex:  # noqa: BLE001
        pytest.skip(f"no OpenGL context: {ex}")
    eng = se.Engine(tmp_path, tmp_path / f"state{pause}", now=c)
    sink = Frames()

    def slow(plan, dt):
        time.sleep(pause)                          # a slow machine: wall time passes, frame time does not
        return r(plan, dt)
    try:
        eng.submit(dict(cmd="slot_from_generator", deck=0, layer=0, column=0, generator="noise"))
        eng.submit(dict(cmd="launch_cell", deck=0, layer=0, column=0, at="now"))
        off.OfflineRender(eng, slow, sink, c).advance(seconds)
        assert r.comp.flash_limit is False                # follows the setting: off unless the performer turned it on
    finally:
        eng.close()
        r.close()
    return sink.frames


def test_gl_offline_frames_do_not_depend_on_wall_time(tmp_path):
    fast = _render(tmp_path, 3.0)
    slow = _render(tmp_path, 3.0, pause=0.01)
    assert len(fast) == len(slow) == 90 and all(f.shape == (90, 160, 3) for f in fast)
    assert all(np.array_equal(a, b) for a, b in zip(fast, slow))


def test_gl_offline_moving_picture_repeats_no_frame(tmp_path):
    frames = _render(tmp_path, 3.0)
    lit = [f for f in frames if f.mean() > 2.0]
    assert len(lit) > 20
    diffs = [np.abs(a.astype(int) - b.astype(int)).mean() for a, b in zip(lit, lit[1:])]
    assert min(diffs) > 0.05, diffs
