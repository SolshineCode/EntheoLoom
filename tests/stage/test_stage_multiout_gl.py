"""Several output windows on real GL: two (and three) HIDDEN, unfocused glfw windows whose contexts share objects. The
program picture is rendered once on the first context; each window draws its own output's crop of it and is read
back. Also the cost of an extra output at 1280x800. Skips cleanly when no hidden OpenGL window can be opened."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
moderngl = pytest.importorskip("moderngl")
glfw = pytest.importorskip("glfw")
from stage.mapping import multiout as M  # noqa: E402
from stage.mapping import outputs as O  # noqa: E402
from stage.mapping.output_pass import MappingOutput, OutputView, wait_fence  # noqa: E402
from stage.render import Compositor  # noqa: E402
import test_stage_render as R  # noqa: E402

OW, OH = 320, 200
PW, PH = 384, 108


def _hints(g):
    g.default_window_hints()
    for h, v in ((g.CONTEXT_VERSION_MAJOR, 3), (g.CONTEXT_VERSION_MINOR, 3), (g.OPENGL_PROFILE, g.OPENGL_CORE_PROFILE),
                 (g.OPENGL_FORWARD_COMPAT, True), (g.VISIBLE, False), (g.FOCUSED, False), (g.AUTO_ICONIFY, False)):
        g.window_hint(h, v)


@pytest.fixture(scope="module")
def wins():
    if not glfw.init():
        pytest.skip("no window system")
    made = []
    try:
        _hints(glfw)
        w1 = glfw.create_window(OW, OH, "test 1", None, None)
        if not w1:
            pytest.skip("no hidden OpenGL window")
        made.append(w1)
        glfw.make_context_current(w1)
        c1 = moderngl.create_context()
        others = []
        for k in (2, 3):
            _hints(glfw)
            w = glfw.create_window(OW, OH, f"test {k}", None, w1)
            made.append(w)
            glfw.make_context_current(w)
            others.append((w, moderngl.create_context()))
        glfw.make_context_current(w1)
        yield dict(w1=w1, c1=c1, others=others)
    finally:
        for w in made:
            glfw.destroy_window(w)
        glfw.terminate()


@pytest.fixture(scope="module")
def cache(wins):
    glfw.make_context_current(wins["w1"])
    c = R.FakeCache(wins["c1"])
    c.add("pat", R.pattern(PW, PH))
    c.add("white", R.flat((1, 1, 1), PW, PH))
    return c


def current(w):
    glfw.make_context_current(w)


def read_screen(ctx):
    a = np.frombuffer(ctx.screen.read(components=3), np.uint8).reshape(OH, OW, 3)[::-1]
    return a.astype(np.float64) / 255.0


def span_store(n=2, overlap=0):
    st = O.MappingStore(None, program_size=(PW, PH))
    for k in range(n):
        st.attach_window(k, (OW, OH))
    st.apply_span(M.span_layout([(OW, OH)] * n, overlap), [(OW, OH)] * n)
    return st


def test_two_hidden_windows_sharing_objects_draw_different_crops_of_one_program_frame(wins, cache):
    (w2, c2), _ = wins["others"]
    current(wins["w1"])
    c1 = wins["c1"]
    st = span_store()
    comp = Compositor(c1, cache, size=(PW, PH), flash_limit=False, **R.EXACT)
    mo = MappingOutput(c1, st, program_size=(PW, PH))
    mo.extra_outputs = [1]
    current(w2)
    view = OutputView.for_window(c2, st, mo, index=1)
    try:
        current(wins["w1"])
        assert mo.render(comp, R.lp(R.plain("pat")), c1.screen, OW, OH, 1 / 60) == "mapped"
        assert comp.stats()["frames"] == 1, "the program picture is rendered once"
        left = read_screen(c1)
        fence = mo.take_fence()
        current(w2)
        assert wait_fence(fence), "the second context waits for the first one's program render on the GPU"
        assert view.draw(c2.screen, OW, OH, 1 / 60) == "mapped"
        right = read_screen(c2)
        current(wins["w1"])
        mid = OH // 2
        # the program's middle band: red ramps 0 -> 1 across its width, green 1 -> 0
        assert left[mid, 2, 0] < 0.05 and abs(left[mid, -3, 0] - 0.5) < 0.04, "left window: the left half"
        assert abs(right[mid, 2, 0] - 0.5) < 0.04 and right[mid, -3, 0] > 0.95, "right window: the right half"
        assert np.allclose(left[2, 2], (1, 0, 0), atol=0.05) and np.allclose(right[2, -3], (0, 1, 0), atol=0.05)
        assert np.allclose(left[-3, 2], (0, 0, 1), atol=0.05) and np.allclose(right[-3, -3], (1, 1, 1), atol=0.05)
        assert np.abs(left[mid, -1, 0] - right[mid, 0, 0]) < 0.03, "the two halves meet without a gap"
        assert comp.stats()["frames"] == 1
        assert c1.screen.glo == 0 and c2.screen.glo == 0, "each window draws into its own default framebuffer"
    finally:
        current(w2)
        view.release()
        current(wins["w1"])
        mo.release()
        comp.release()


def test_three_windows_with_an_overlap_and_the_edge_blend(wins, cache):
    (w2, c2), (w3, c3) = wins["others"]
    current(wins["w1"])
    c1 = wins["c1"]
    st = span_store(3, overlap=40)
    comp = Compositor(c1, cache, size=(PW, PH), flash_limit=False, **R.EXACT)
    mo = MappingOutput(c1, st, program_size=(PW, PH))
    mo.extra_outputs = [1, 2]
    views = []
    for k, (w, c) in enumerate(wins["others"], start=1):
        current(w)
        views.append(OutputView.for_window(c, st, mo, index=k))
    try:
        current(wins["w1"])
        mo.render(comp, R.lp(R.plain("white")), c1.screen, OW, OH, 1 / 60)
        shots = [read_screen(c1)]
        f = mo.take_fence()
        for (w, c), v in zip(wins["others"], views):
            current(w)
            wait_fence(f)
            v.draw(c.screen, OW, OH, 1 / 60)
            shots.append(read_screen(c))
        current(wins["w1"])
        row = [s[OH // 2, :, 0] for s in shots]
        assert row[0][:OW - 40].min() > 0.99 and row[0][-1] < 0.1, "left: full, ramps down over its right 40 px"
        assert row[1][0] < 0.1 and row[1][-1] < 0.1 and row[1][OW // 2] > 0.99, "middle: ramps at both edges"
        assert row[2][0] < 0.1 and row[2][40:].min() > 0.99, "right: ramps up over its left 40 px"
        assert np.all(np.diff(row[0][OW - 40:]) <= 1e-9), "a monotone ramp"
    finally:
        for (w, _), v in zip(wins["others"], views):
            current(w)
            v.release()
        current(wins["w1"])
        mo.release()
        comp.release()


def test_the_limiter_gets_one_weights_row_per_output(wins, cache):
    (w2, c2), _ = wins["others"]
    current(wins["w1"])
    c1 = wins["c1"]
    st = span_store()
    comp = Compositor(c1, cache, size=(PW, PH), **R.EXACT)
    mo = MappingOutput(c1, st, program_size=(PW, PH))
    try:
        mo.render(comp, R.lp(), c1.screen, OW, OH, 1 / 60)
        assert comp._lim.weights.ndim == 1, "one window: the old weights"
        mo.extra_outputs = [1]
        mo.render(comp, R.lp(), c1.screen, OW, OH, 1 / 60)
        w = comp._lim.weights
        assert w.shape == (2, 576) and w[0].sum() == pytest.approx(1.0, abs=0.01) and w[1].sum() == pytest.approx(1.0, abs=0.01)
        g = w.reshape(2, 18, 32)
        assert g[0, :, 16:].sum() == 0 and g[1, :, :16].sum() == 0
        delete = mo.take_fence()
        from stage.mapping.output_pass import delete_fence
        delete_fence(delete)
    finally:
        mo.release()
        comp.release()


def test_a_minimised_main_window_still_renders_the_program_for_the_others(wins, cache):
    current(wins["w1"])
    c1 = wins["c1"]
    st = span_store()
    comp = Compositor(c1, cache, size=(PW, PH), flash_limit=False, **R.EXACT)
    mo = MappingOutput(c1, st, program_size=(PW, PH))
    mo.extra_outputs = [1]
    try:
        assert mo.render(comp, R.lp(R.plain("pat")), c1.screen, 0, 0, 1 / 60) == "skip"
        assert mo.program_frames == 1 and mo.take_fence() is not None
        assert comp.final_output is not None, "the recorder and the monitors still get the program picture"
    finally:
        mo.release()
        comp.release()


def test_releasing_a_view_keeps_the_shared_program_texture_alive(wins, cache):
    (w2, c2), _ = wins["others"]
    current(wins["w1"])
    c1 = wins["c1"]
    st = span_store()
    comp = Compositor(c1, cache, size=(PW, PH), flash_limit=False, **R.EXACT)
    mo = MappingOutput(c1, st, program_size=(PW, PH))
    mo.extra_outputs = [1]
    try:
        current(w2)
        OutputView.for_window(c2, st, mo, index=1).release()
        v2 = OutputView.for_window(c2, st, mo, index=1)
        current(wins["w1"])
        mo.render(comp, R.lp(R.plain("pat")), c1.screen, OW, OH, 1 / 60)
        f = mo.take_fence()
        current(w2)
        wait_fence(f)
        v2.draw(c2.screen, OW, OH, 1 / 60)
        assert read_screen(c2)[2, -3, 1] > 0.9, "the right half's green corner: the texture was not deleted"
        v2.release()
    finally:
        current(wins["w1"])
        mo.release()
        comp.release()


@pytest.mark.real_card("a limit of milliseconds a frame")
def test_cost_of_an_extra_output_at_1280x800(capsys):
    """GPU and CPU time one extra output window adds per frame at 1280 x 800: switch context, wait on the fence, draw
    one full-frame cropped surface with an edge blend from the shared program, switch back. Swaps are not counted
    (a hidden window's swap does not wait for a display)."""
    if not glfw.init():
        pytest.skip("no window system")
    made = []
    try:
        _hints(glfw)
        w1 = glfw.create_window(1280, 800, "cost 1", None, None)
        if not w1:
            pytest.skip("no hidden OpenGL window")
        made.append(w1)
        glfw.make_context_current(w1)
        glfw.swap_interval(0)
        c1 = moderngl.create_context()
        _hints(glfw)
        w2 = glfw.create_window(1280, 800, "cost 2", None, w1)
        made.append(w2)
        glfw.make_context_current(w2)
        glfw.swap_interval(0)
        c2 = moderngl.create_context()
        glfw.make_context_current(w1)
        cache = R.FakeCache(c1)
        cache.add("pat", R.pattern(1280, 720))
        st = O.MappingStore(None, program_size=(1280, 720))
        for k in (0, 1):
            st.attach_window(k, (1280, 800))
        st.apply_span(M.span_layout([(1280, 800)] * 2, 128), [(1280, 800)] * 2)
        comp = Compositor(c1, cache, size=(1280, 720), **R.EXACT)
        mo = MappingOutput(c1, st, program_size=(1280, 720))
        glfw.make_context_current(w2)
        view = OutputView.for_window(c2, st, mo, index=1)
        glfw.make_context_current(w1)
        plan = R.lp(R.plain("pat"))

        def frame(extra):
            glfw.make_context_current(w1)
            mo.render(comp, plan, c1.screen, 1280, 800, 1 / 60)
            f = mo.take_fence()
            if extra:
                glfw.make_context_current(w2)
                wait_fence(f)
                view.draw(c2.screen, 1280, 800, 1 / 60)
                c2.finish()
                glfw.make_context_current(w1)
            from stage.mapping.output_pass import delete_fence
            delete_fence(f)
            c1.finish()

        mo.extra_outputs = [1]
        res = {}
        for extra in (False, True, False, True):
            for _ in range(10):
                frame(extra)
            t0 = time.perf_counter()
            for _ in range(60):
                frame(extra)
            res.setdefault(extra, []).append((time.perf_counter() - t0) / 60 * 1000)
        one, two = min(res[False]), min(res[True])
        with capsys.disabled():
            print(f"\n[extra output 1280x800] main window only: {one:.3f} ms/frame, with one extra output: {two:.3f} ms/frame, "
                  f"added: {two - one:.3f} ms")
        assert two - one < 4.0
        glfw.make_context_current(w2)
        view.release()
        glfw.make_context_current(w1)
        mo.release()
        comp.release()
    finally:
        for w in made:
            glfw.destroy_window(w)                     # glfw itself is left to the module's fixture (or the process)
