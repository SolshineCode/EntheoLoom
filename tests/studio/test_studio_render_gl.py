"""studio.render on a hidden standalone OpenGL context: every look closes its loop, feedback looks converge, seeds and
palettes act, blacks are black, alpha is straight. Skipped when no OpenGL 3.3 context can be made.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
moderngl = pytest.importorskip("moderngl")
from loopkit import seam  # noqa: E402
from studio import looks as lk  # noqa: E402
from studio.render import Renderer  # noqa: E402

W, H = 128, 72
N = 48                      # frames per test loop: few frames, so each step is large and a bad seam stands out
# (at 24 the seam metric's local window spans a sixth of the loop and real speed changes start to count as seams)
SEAM_MAX = 1.5              # loopkit's "already a clean loop" bound (ingest_loops.EXACT_SCORE_MAX)
ALL = lk.names()
PLAIN = [n for n in ALL if not lk.load(n).feedback]
FEEDBACK = [n for n in ALL if lk.load(n).feedback]


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no OpenGL 3.3 context: {e}")
    yield c
    c.release()


@pytest.fixture(scope="module")
def rd(ctx):
    r = Renderer(ctx, (W, H))
    yield r
    r.release()


def _diff(a, b):
    return np.abs(a.astype(np.int16) - b.astype(np.int16))


@pytest.mark.parametrize("name", PLAIN)
def test_frame_n_equals_frame_0(rd, name):
    rd.set_look(lk.load(name), seed=3, beats=8, frames=N)
    f0, fn = rd.render(0.0), rd.render(1.0)
    d = _diff(f0, fn)
    assert d.max() <= 3, f"{name}: phase 1 differs from phase 0 by up to {d.max()}"
    assert d.mean() < 0.05


@pytest.mark.parametrize("name", ALL)
def test_last_to_first_step_is_a_normal_step(rd, name):
    rd.set_look(lk.load(name), seed=3, beats=8, frames=N)
    frames = list(rd.frames(N))
    assert len(frames) == N
    m = seam.seam_metrics(frames)
    assert m["score"] is not None, f"{name} does not move"
    assert m["score"] <= SEAM_MAX and not m["stall"], f"{name}: {m}"


@pytest.fixture(scope="module")
def rd_big(ctx):
    r = Renderer(ctx, (2 * W, 2 * H))
    yield r
    r.release()


@pytest.mark.parametrize("name", ALL)
def test_look_is_not_blank_and_has_true_black_when_transparent(rd_big, name):
    look = lk.load(name)
    rd = rd_big
    rd.set_look(look, seed=1, beats=8, frames=N)
    f = rd.render(0.25) if not look.feedback else list(rd.frames(N))[N // 4]
    rgb = f[..., :3]
    assert rgb.max() >= 150, f"{name} is too dark (max {rgb.max()})"
    assert rgb.astype(float).mean() >= 3, f"{name} is nearly empty"
    if look.transparent:
        black = (rgb.max(-1) <= 2).mean()
        assert black >= 0.05, f"{name} declares a transparent background but only {black:.1%} of pixels are black"


def test_seed_is_the_only_randomness(rd):
    look = lk.load("starfield")
    rd.set_look(look, seed=5, beats=8, frames=N)
    a = rd.render(0.4)
    b = rd.render(0.4)
    assert np.array_equal(a, b)
    rd.set_look(look, seed=6, beats=8, frames=N)
    c = rd.render(0.4)
    assert _diff(a, c).mean() > 1.0


def test_palette_changes_the_colours_not_the_structure(rd):
    look = lk.load("flower_of_life")
    rd.set_look(look, palette="neon", seed=1, beats=8, frames=N)
    a = rd.render(0.1)
    rd.set_look(look, palette="ice", seed=1, beats=8, frames=N)
    b = rd.render(0.1)
    assert _diff(a, b).mean() > 2.0
    lit_a, lit_b = a[..., :3].max(-1) > 8, b[..., :3].max(-1) > 8
    assert (lit_a == lit_b).mean() > 0.85


def test_every_palette_works_with_a_look(rd):
    from studio import palettes
    look = lk.load("ring_tunnel")
    for name in palettes.names():
        rd.set_look(look, palette=name, seed=1, beats=8, frames=N)
        assert rd.render(0.0)[..., :3].max() > 60, name


def test_alpha_output_is_straight_alpha_from_brightness(rd):
    look = lk.load("flower_of_life")
    rd.set_look(look, seed=1, beats=8, frames=N)
    opaque = rd.render(0.2).astype(float)
    rgba = rd.render(0.2, alpha=True).astype(float)
    a = rgba[..., 3:] / 255.0
    assert np.allclose(rgba[..., 3], opaque[..., :3].max(-1), atol=3)
    pre = rgba[..., :3] * a
    assert np.abs(pre - opaque[..., :3]).mean() < 1.5
    assert (rgba[..., 3] == 0).mean() > 0.05          # the background is fully transparent


def test_supersampled_output_has_the_asked_size_and_smoother_edges(ctx):
    look = lk.load("metatron")
    r1, r2 = Renderer(ctx, (W, H), supersample=1), Renderer(ctx, (W, H), supersample=3)
    try:
        for r in (r1, r2):
            r.set_look(look, seed=1, beats=8, frames=N)
        a, b = r1.render(0.0), r2.render(0.0)
        assert a.shape == b.shape == (H, W, 4)
        # more partially covered (in-between) pixels when supersampled: lines are filtered over more samples
        mid = lambda f: ((f[..., :3].max(-1) > 10) & (f[..., :3].max(-1) < 200)).mean()
        assert mid(b) >= mid(a) * 0.9
        assert _diff(a, b).mean() < 12
    finally:
        r1.release()
        r2.release()


@pytest.mark.parametrize("name", FEEDBACK)
def test_feedback_look_converges_and_closes(rd, name):
    rd.set_look(lk.load(name), seed=2, beats=8, frames=N)
    frames = list(rd.frames(N))
    w = rd.warmup
    assert w is not None and w.passes >= 2
    assert w.converged, f"{name} did not converge: residuals {w.history}"
    m = seam.seam_metrics(frames)
    assert m["score"] <= SEAM_MAX and not m["stall"], f"{name}: {m}"


def test_a_look_that_does_not_close_is_caught(rd):
    """The test above can fail: a motion of 0.37 cycles per loop leaves a visible seam."""
    bad = lk.from_dict(dict(name="bad", title="Bad", family="mandala", description="does not close", shader=None,
                            palette="neon", beats=[8], tags=["test"], variation_axes=["w"],
                            params={"w": {"min": 0.0, "max": 1.0, "default": 0.5}},
                            source="vec3 look(vec2 p, vec2 uv) { float a = TAU * u_phase * 0.37;"
                                   " return vec3(aa_line(length(p - 0.5 * vec2(cos(a), sin(a))) - 0.2, 0.03)); }"))
    rd.set_look(bad, seed=1, beats=8, frames=N)
    m = seam.seam_metrics(list(rd.frames(N)))
    assert m["score"] > 3.0


def test_compile_errors_name_the_look(rd):
    broken = lk.from_dict(dict(name="broken", title="B", family="mandala", description="d", shader=None,
                               palette="neon", beats=[8], tags=["test"], variation_axes=["w"],
                               params={"w": {"min": 0.0, "max": 1.0, "default": 0.5}},
                               source="vec3 look(vec2 p, vec2 uv) { return undefined_thing; }"))
    with pytest.raises(RuntimeError, match="broken"):
        rd.set_look(broken, seed=1, beats=8, frames=N)


def test_gpu_timing_returns_numbers(rd):
    rd.set_look(lk.load("ring_tunnel"), seed=1, beats=8, frames=N)
    ms = rd.gpu_ms(repeats=3)
    assert len(ms) == 3 and all(m >= 0 for m in ms)
