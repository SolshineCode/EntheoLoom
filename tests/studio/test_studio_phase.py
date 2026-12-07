"""studio.phase: the pure maths that makes every look close (phase, whole cycles, looping noise, seeds, convergence)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from studio import phase as ph  # noqa: E402


def test_frames_for_is_exact_or_refused():
    assert ph.frames_for(8, 120, 30) == 120
    assert ph.frames_for(4, 120, 60) == 120
    assert ph.frames_for(16, 120, 30) == 240
    with pytest.raises(ValueError):
        ph.frames_for(8, 128, 30)          # 112.5 frames: a loop of that length cannot close on a frame


def test_frame_phase_runs_from_zero_up_to_but_not_including_one():
    n = 120
    ps = [ph.frame_phase(i, n) for i in range(n)]
    assert ps[0] == 0.0 and ps[-1] < 1.0
    assert ph.frame_phase(n, n) == 1.0      # frame N is phase 1, which must look like frame 0
    steps = np.diff(ps + [1.0])
    assert np.allclose(steps, 1.0 / n)
    with pytest.raises(ValueError):
        ph.frame_phase(0, 0)


@pytest.mark.parametrize("rate,beats,want", [
    (1, 4, 1), (1, 8, 2), (1, 16, 4), (0.25, 16, 1), (0.5, 8, 1), (-1, 8, -2), (0, 8, 0),
    (0.1, 4, 1),     # any non-zero rate moves at least one whole cycle (never a frozen look by rounding)
    (-0.1, 4, -1), (0.75, 8, 2),
])
def test_loop_cycles_is_a_whole_number_per_loop(rate, beats, want):
    c = ph.loop_cycles(rate, beats)
    assert isinstance(c, int) and c == want


def test_loop_cycles_refuses_non_finite():
    with pytest.raises(ValueError):
        ph.loop_cycles(float("nan"), 8)
    with pytest.raises(ValueError):
        ph.loop_cycles(1, 0)


def test_angles_of_whole_cycles_close():
    for cycles in (-3, -1, 0, 1, 2, 7):
        a0, a1 = ph.angle(0.0, cycles), ph.angle(1.0, cycles)
        assert math.isclose(math.cos(a0), math.cos(a1), abs_tol=1e-9)
        assert math.isclose(math.sin(a0), math.sin(a1), abs_tol=1e-9)


def test_circle_coords_close_and_keep_their_radius():
    for cycles in (1, 2, 5):
        a = np.array(ph.circle(0.0, cycles, 1.7))
        b = np.array(ph.circle(1.0, cycles, 1.7))
        assert np.allclose(a, b, atol=1e-9)
        for p in np.linspace(0, 1, 9):
            assert math.isclose(math.hypot(*ph.circle(p, cycles, 1.7)), 1.7, rel_tol=1e-9)


def test_loop_noise_reference_closes_and_moves_smoothly():
    """The CPU reference of the shader's looping noise: a 2D field sampled on a circle through 4D noise."""
    xs = np.linspace(-2, 2, 33)
    x, y = np.meshgrid(xs, xs)
    f0 = ph.loop_noise(x, y, 0.0, cycles=2, radius=0.8)
    f1 = ph.loop_noise(x, y, 1.0, cycles=2, radius=0.8)
    assert np.allclose(f0, f1, atol=1e-6)
    frames = [ph.loop_noise(x, y, i / 48, cycles=2, radius=0.8) for i in range(48)]
    steps = [np.abs(frames[i] - frames[i - 1]).mean() for i in range(48)]   # i=0 is the wrap step
    assert steps[0] <= 1.5 * np.median(steps)
    assert np.std(f0) > 0.05                     # it is a real field, not a constant
    assert np.abs(f0).max() <= 1.5


def test_loop_noise_differs_by_seed_offset():
    xs = np.linspace(-1, 1, 9)
    x, y = np.meshgrid(xs, xs)
    a = ph.loop_noise(x, y, 0.3, 1, 0.8, offset=ph.seed_offsets(1))
    b = ph.loop_noise(x, y, 0.3, 1, 0.8, offset=ph.seed_offsets(2))
    assert np.abs(a - b).mean() > 0.05


def test_seed_offsets_are_pure_and_bounded():
    a, b = ph.seed_offsets(7), ph.seed_offsets(7)
    assert a == b and len(a) == 4
    assert all(0.0 <= v < ph.SEED_SPAN for v in a)
    assert ph.seed_offsets(8) != a
    assert len({ph.seed_offsets(s) for s in range(200)}) == 200


def test_seed_unit_is_a_pure_function_of_seed_and_key():
    assert ph.seed_unit(3, "rings") == ph.seed_unit(3, "rings")
    assert ph.seed_unit(3, "rings") != ph.seed_unit(3, "width")
    vals = [ph.seed_unit(s, "k") for s in range(1000)]
    assert 0.0 <= min(vals) and max(vals) < 1.0
    assert 0.4 < float(np.mean(vals)) < 0.6


def test_convergence_stops_when_frame_zero_settles():
    c = ph.Convergence(threshold=0.5, max_passes=8)
    base = np.zeros((4, 4))
    assert c.push(base + 50) is False            # first pass: nothing to compare with
    assert c.push(base + 20) is False            # moved 30
    assert c.push(base + 20.2) is True           # moved 0.2 < 0.5
    assert c.passes == 3 and c.converged and c.residual == pytest.approx(0.2)


def test_convergence_caps_the_number_of_passes():
    c = ph.Convergence(threshold=0.01, max_passes=3)
    done = [c.push(np.full((2, 2), float(k * 10))) for k in range(3)]
    assert done == [False, False, True]
    assert c.passes == 3 and not c.converged and c.residual == pytest.approx(10.0)


def test_convergence_refuses_bad_settings():
    with pytest.raises(ValueError):
        ph.Convergence(threshold=0.1, max_passes=1)
    with pytest.raises(ValueError):
        ph.Convergence(threshold=-1, max_passes=4)
