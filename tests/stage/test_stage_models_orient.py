"""Facing a 3D model by hand: `turn` (heading about the upright axis, added to the spin) and `roll` (banking about the
view axis) in object mode. Rotation order: heading, then tilt towards the viewer, then roll about the view axis."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage import effects as fx  # noqa: E402
from stage.render import models as rm  # noqa: E402


def apply(m, v):
    return (np.asarray(m, np.float64) @ np.array([*v, 1.0]))[:3]


def test_roll_defaults_leave_the_old_view_unchanged():
    assert np.array_equal(rm.model_view(0.7, 0.3, 0.9), rm.model_view(0.7, 0.3, 0.9, 0.0))


def test_a_turn_heads_the_model_about_its_upright_axis():
    m = rm.model_view(math.pi / 2, 0.0, 1.0)
    assert apply(m, (1, 0, 0)) == pytest.approx((0, 0, -rm.DIST - 1), abs=1e-6)     # the right side goes away from us
    assert apply(m, (0, 1, 0)) == pytest.approx((0, 1, -rm.DIST), abs=1e-6)


def test_a_positive_roll_banks_clockwise_as_seen():
    m = rm.model_view(0.0, 0.0, 1.0, math.pi / 2)
    assert apply(m, (1, 0, 0)) == pytest.approx((0, -1, -rm.DIST), abs=1e-6)        # the right side drops to the bottom
    assert apply(m, (0, 0, 1)) == pytest.approx((0, 0, -rm.DIST + 1), abs=1e-6)     # the view axis does not move


def test_heading_then_tilt_then_roll_combined():
    m = rm.model_view(math.pi / 2, math.pi / 2, 1.0, math.pi / 2)
    # +x: heading takes it to -z, tilt to +y, roll (clockwise) to +x
    assert apply(m, (1, 0, 0)) == pytest.approx((1, 0, -rm.DIST), abs=1e-6)


def test_tilt_and_roll_stay_screen_relative_whatever_the_heading():
    for heading in (0.0, 1.0, 2.5):
        m = rm.model_view(heading, 0.0, 1.0, math.pi / 2)                          # roll only: the upright axis goes sideways on screen
        assert apply(m, (0, 1, 0)) == pytest.approx((1, 0, -rm.DIST), abs=1e-6)


def test_the_bank_has_turn_last_wrapping_and_neutral():
    names = [p.name for p in fx.MODEL["params"]]
    i = names.index("turn")
    assert names[i - 1] == "gap" and names[i + 1:i + 14] == ["scene_bounce", "scene_kick", "scene_drift", "scene_glow", "scene_phase", "close", "aim_x", "aim_y", "graze", "glide", "cruise", "orbit", "projector"]   # then the 3D scene ones, close flight, the calibrated camera
    p = {q.name: q for q in fx.MODEL["params"]}["turn"]
    assert (p.lo, p.hi, p.default, p.wrap) == (-1, 1, 0, True)
    assert p.clean(1.5) == pytest.approx(-0.5) and p.clean(-1.0) == -1.0
    r = {q.name: q for q in fx.MODEL["params"]}["roll"]
    assert (r.lo, r.hi, r.default) == (-1, 1, 0)


def _angles(monkeypatch):
    seen = []
    real = rm.model_view
    monkeypatch.setattr(rm, "model_view", lambda turn, tilt, size, roll=0.0: seen.append((turn, tilt, roll)) or real(turn, tilt, size, roll))
    return seen


# ---------------------------------------------------------------- drawing (needs OpenGL 3.3)

moderngl = pytest.importorskip("moderngl")
from test_stage_model_textures import QUAD_T, QUAD_UV, QUAD_V, picture, png, textured  # noqa: E402
from test_stage_models_gl import lit  # noqa: E402
from test_stage_models_looks_gl import ctx, env, look, settle, shot  # noqa: E402,F401
from test_stage_model_textures import dominant, quarters  # noqa: E402

FACE = dict(own_colors=1, speed=0.0, tilt=0.0)


@pytest.fixture()
def quad(env):
    (env["dir"] / "quad.glb").write_bytes(textured(png(picture())))
    return env


def test_turn_half_a_quarter_turn_shows_the_quad_edge_on_and_zero_faces_us(quad):
    img = settle(quad, look(quad, "model:quad", **FACE))
    ys, xs = np.nonzero(lit(img))
    face_w = xs.max() - xs.min() + 1
    edge = shot(quad, look(quad, "model:quad", turn=0.5, **FACE))
    m = lit(edge)
    assert not m.any() or (np.nonzero(m)[1].max() - np.nonzero(m)[1].min() + 1) < 0.1 * face_w
    back = shot(quad, look(quad, "model:quad", turn=0.0, **FACE))
    assert np.array_equal(lit(back), lit(img))


def test_turn_one_and_minus_one_are_the_same_heading(quad):
    settle(quad, look(quad, "model:quad", **FACE))
    a = shot(quad, look(quad, "model:quad", turn=-1.0, **FACE))
    b = shot(quad, look(quad, "model:quad", turn=0.0, **FACE))
    assert np.array_equal(lit(a), lit(b))
    c = shot(quad, look(quad, "model:quad", turn=-0.5, **FACE))
    d = shot(quad, look(quad, "model:quad", turn=0.5, **FACE))
    assert abs(lit(c).sum() - lit(d).sum()) < 40                                   # both edge on


def test_roll_half_banks_the_picture_a_quarter_turn_clockwise(quad):
    settle(quad, look(quad, "model:quad", **FACE))
    img = shot(quad, look(quad, "model:quad", roll=0.5, **FACE))
    assert [dominant(c) for c in quarters(img)] == ["b", "r", "white", "g"]


def test_with_speed_zero_the_heading_holds_over_time_and_with_speed_it_offsets_the_spin(quad):
    settle(quad, look(quad, "model:quad", **FACE))
    a = shot(quad, look(quad, "model:quad", turn=0.25, **FACE), beat=0.0)
    b = shot(quad, look(quad, "model:quad", turn=0.25, **FACE), beat=3.0, dt=1.0)
    assert np.array_equal(lit(a), lit(b))


def test_changing_turn_does_not_jump_the_spin_phase(quad, monkeypatch):
    seen = _angles(monkeypatch)
    settle(quad, look(quad, "model:quad", **dict(FACE, speed=1.0)))
    seen.clear()
    for k, t in enumerate([0.0, 0.0, 0.5, 0.5, 0.0, -0.25, -0.25]):
        shot(quad, look(quad, "model:quad", turn=t, **dict(FACE, speed=1.0)), beat=0.5 * (k + 1), dt=0.1)
    spin = [a - t * math.pi for (a, _, _), t in zip(seen, [0.0, 0.0, 0.5, 0.5, 0.0, -0.25, -0.25])]
    steps = np.diff(spin)
    assert len(steps) == 6 and np.allclose(steps, steps[0], atol=1e-6) and steps[0] > 0


def test_fly_mode_ignores_turn(quad, monkeypatch):
    settle(quad, look(quad, "model:quad", **dict(FACE, fly=1)))
    a = shot(quad, look(quad, "model:quad", **dict(FACE, fly=1)))
    b = shot(quad, look(quad, "model:quad", turn=0.5, **dict(FACE, fly=1)))
    assert np.array_equal(a, b)


def test_copies_still_work_with_a_turn_and_a_roll(quad):
    settle(quad, look(quad, "model:quad", **FACE))
    img = shot(quad, look(quad, "model:quad", turn=0.1, roll=0.1, copies=3, spread=0.5, **FACE))
    assert lit(img).sum() > 100


# ---------------------------------------------------------------- engine: LFO and Randomize

from test_stage_engine import comp as _comp, errors, run, send  # noqa: E402,F401
from test_stage_engine import env as eng  # noqa: E402,F401
from test_stage_meshes import cube_glb  # noqa: E402


@pytest.fixture
def cell(eng):
    d = eng.root / "models"
    d.mkdir()
    (d / "cube.glb").write_bytes(cube_glb())
    send(eng, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="cube"))
    assert errors(eng) == []
    return eng


def test_turn_can_be_driven_by_an_lfo(cell):
    send(cell, dict(cmd="driver_add", path="clip/0/0/0/gen/turn", spec=dict(kind="lfo", amount=1.0, mode="add")))
    assert errors(cell) == []
    bank = cell.comp.slot(0, 0, 0).gen
    assert bank.drivers("turn")
    sg = dict(level=0.0, low=0.0, mid=0.0, high=0.0, kick=0.0, snare=0.0, hat=0.0, onset=0.0, flux=0.0, beat=0.0,
              beat_phase=0.0, bar_phase=0.0, phrase_phase=0.0, bpm=120.0, clip_pos=0.0)
    seen = set()
    for k in range(40):
        sg["beat"] = k * 0.1
        sg["beat_phase"] = (k * 0.1) % 1.0
        seen.add(round(bank.values(0.05, sg, names=("turn",))["turn"], 2))
    assert len(seen) > 5 and all(-1.0 <= v <= 1.0 for v in seen)


def test_randomize_turns_freely_and_leaves_roll_alone(cell):
    send(cell, dict(cmd="set", path="clip/0/0/0/gen/roll", value=0.25))
    turns = set()
    for seed in range(20):
        send(cell, dict(cmd="slot_randomize_gen", deck=0, layer=0, column=0, seed=seed))
        g = cell.comp.slot(0, 0, 0).gen
        assert g.base("roll") == 0.25
        assert -1.0 <= g.base("turn") < 1.0
        turns.add(round(g.base("turn"), 2))
    assert len(turns) > 10
