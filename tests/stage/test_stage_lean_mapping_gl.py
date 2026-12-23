"""Lean Mode's bounded mapping picture on a real OpenGL context (software will do): the same picture as at full size, only softer,
and not one bit different when there is no bound."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("moderngl")
import test_stage_mapping_gl as G  # noqa: E402
import test_stage_render as R  # noqa: E402
from test_stage_mapping_gl import cache, ctx  # noqa: E402,F401
from stage.lean import patterns, speedstages  # noqa: E402
from stage.mapping.output_pass import MappingOutput  # noqa: E402
from stage.render import Compositor  # noqa: E402

FULL = (1280, 720)


def picture(ctx, cache, kind, limit, frames=2, dark=False):  # noqa: F811
    st = G.mstore()
    st.attach_output(None, FULL)
    for c in speedstages.mapping_commands(kind, FULL):
        st.command(c)
    st.dark = dark
    comp = Compositor(ctx, cache, size=(G.PW, G.PH), flash_limit=False, **R.EXACT)
    mo = MappingOutput(ctx, st, program_size=(G.PW, G.PH))
    mo.limit = limit
    f = G.window(ctx, FULL)
    try:
        for _ in range(frames):
            mode = mo.render(comp, G.plan_pat(), f, *FULL, 1 / 30)
        return np.frombuffer(f.read(components=3), np.uint8).reshape(FULL[1], FULL[0], 3).astype(int), mode, mo.mapped[0] if mo.mapped else None
    finally:
        for o in (comp, mo, f):
            o.release()


@pytest.mark.parametrize("kind", ["flat4", "cutout", "curved1", "none"])
def test_no_bound_and_a_bound_larger_than_the_window_are_bit_for_bit_the_same(ctx, cache, kind):  # noqa: F811
    a, mode, _ = picture(ctx, cache, kind, None)
    b, _, _ = picture(ctx, cache, kind, (4000, 3000))
    assert np.array_equal(a, b) and mode == ("direct" if kind == "none" else "mapped")


@pytest.mark.parametrize("kind", ["flat4", "flat12", "cutout", "curved4"])
def test_the_bounded_picture_shows_the_same_things_in_the_same_places(ctx, cache, kind):  # noqa: F811
    a, _, _ = picture(ctx, cache, kind, None)
    b, mode, drawn = picture(ctx, cache, kind, (640, 360))
    assert mode == "mapped" and drawn == (640, 360)
    assert np.abs(a - b).mean() < 6 and a.max() > 200
    la, lb = a.sum(2) > 60, b.sum(2) > 60
    assert (la != lb).mean() < 0.02, "the outlines are where they were, within about a pixel of the smaller picture"


def test_black_is_black_when_bounded_too(ctx, cache):  # noqa: F811
    assert picture(ctx, cache, "cutout", (640, 360), dark=True)[0].max() == 0


def test_changing_the_size_while_it_runs_is_no_trouble(ctx, cache):  # noqa: F811
    st = G.mstore()
    st.attach_output(None, FULL)
    for c in speedstages.mapping_commands("flat4", FULL):
        st.command(c)
    comp = Compositor(ctx, cache, size=(G.PW, G.PH), flash_limit=False, **R.EXACT)
    mo = MappingOutput(ctx, st, program_size=(G.PW, G.PH))
    f = G.window(ctx, FULL)
    assert ctx.error is not None                       # reading it clears what an earlier test left
    try:
        for limit in (None, (960, 540), (640, 360), None, (854, 480)):
            mo.limit = limit
            assert mo.render(comp, G.plan_pat(), f, *FULL, 1 / 30) == "mapped" and f.read(components=3) != bytes(FULL[0] * FULL[1] * 3)
            assert ctx.error == "GL_NO_ERROR", limit
    finally:
        for o in (comp, mo, f):
            o.release()


def test_the_graphics_chip_takes_the_made_up_loops(ctx, tmp_path):  # noqa: F811
    from loopkit import library
    from stage.decode.cache import ClipCache
    from stage.decode.loader import LoopLoader
    import time
    ids = patterns.make_library(tmp_path, loops=1, size=(64, 32), count=6)
    loader = LoopLoader()
    c = ClipCache(ctx, loader, vram_budget_mb=16)
    try:
        c.want(ids[0], library.clip_paths(tmp_path, "speed-test-1").video)
        end = time.time() + 20
        while time.time() < end and c.stats()["loading"] + (c.stats()["clips"] == 0):
            c.service()
            time.sleep(0.01)
        assert c.stats()["clips"] == 1 and c.stats()["failed"] == 0
        c.clear()
        assert c.stats()["clips"] == 0 and c.stats()["bytes"] == 0
    finally:
        c.release()
        loader.close()


def test_outlines_over_a_bounded_picture_do_not_work_everything_out_twice_a_frame(ctx, cache):  # noqa: F811
    st = G.mstore()
    st.attach_output(None, FULL)
    for c in speedstages.mapping_commands("curved4", FULL):
        st.command(c)
    st.command(dict(cmd="surf", op="outline", on=True))
    comp = Compositor(ctx, cache, size=(G.PW, G.PH), flash_limit=False, **R.EXACT)
    mo = MappingOutput(ctx, st, program_size=(G.PW, G.PH))
    mo.limit = (640, 360)
    f = G.window(ctx, FULL)
    try:
        for _ in range(4):
            mo.render(comp, G.plan_pat(), f, *FULL, 1 / 30)
        items = mo.surf._items, mo.surf_full._items
        mo.render(comp, G.plan_pat(), f, *FULL, 1 / 30)
        assert mo.surf._items is items[0] and mo.surf_full._items is items[1]
    finally:
        for o in (comp, mo, f):
            o.release()
