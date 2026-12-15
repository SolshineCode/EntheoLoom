"""3D morphs, the pure part (stage/morph.py): timing, the chain, blending two clips' controls, parsing a draw."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import effects as fx  # noqa: E402
from stage import morph  # noqa: E402

STEPS = [i / 400 for i in range(401)]


@pytest.mark.parametrize("snap", [0.0, 0.3, 0.6, 1.0])
def test_ease_ends_are_exact_and_it_never_runs_far_past_the_new_form(snap):
    assert morph.ease(0.0, snap) == 0.0 and morph.ease(1.0, snap) == 1.0
    ys = [morph.ease(u, snap) for u in STEPS]
    assert min(ys) >= 0.0 and max(ys) <= 1.0 + morph.OVERSHOOT
    assert max(abs(b - a) for a, b in zip(ys, ys[1:])) < 0.05        # continuous: no jump at any snap


def test_snap_0_is_even_and_snap_1_holds_rushes_overshoots_and_locks():
    assert all(morph.ease(u, 0.0) == u for u in STEPS)
    ys = [morph.ease(u, 1.0) for u in STEPS]
    assert all(y == 0.0 for u, y in zip(STEPS, ys) if u <= morph.HOLD)             # the old form is held
    assert all(abs(y - 1.0) < 1e-9 for u, y in zip(STEPS, ys) if u >= 1.0 - morph.HOLD)   # the new one locks
    assert max(ys) > 1.02                                                          # it runs a little past, then settles
    first = next(u for u, y in zip(STEPS, ys) if y >= 1.0)
    assert first < 0.6                                                             # the change itself is a rush
    rising = [b - a for (u, a), b in zip(zip(STEPS, ys), ys[1:]) if u < first - 0.01]
    assert min(rising) >= 0.0                                                      # and never goes back before it arrives


def test_ease_takes_nonsense():
    assert morph.ease(float("nan"), 0.6) == 0.0 and morph.ease(2.0, 0.6) == 1.0 and morph.ease("x", None) == 0.0


def test_chain_loops_round_and_a_transition_stops_at_its_ends():
    assert morph.chain(0.0, 3) == (0, 1, 0.0)
    assert morph.chain(1.25, 3) == (1, 2, 0.25)
    i, j, u = morph.chain(2.5, 3)
    assert (i, j, u) == (2, 0, 0.5)                                  # the last model re-forms into the first
    assert morph.chain(3.0, 3) == morph.chain(0.0, 3) and morph.chain(-0.5, 3) == (2, 0, 0.5)
    assert morph.chain(0.4, 2, loop=False) == (0, 1, 0.4)
    assert morph.chain(1.0, 2, loop=False) == (0, 1, 1.0) and morph.chain(7.0, 2, loop=False) == (0, 1, 1.0)
    assert morph.chain(-1.0, 2, loop=False) == (0, 1, 0.0)
    assert morph.chain(0.3, 1) == (0, 0, 0.0)


def test_place_uses_the_control_the_travel_or_the_transition():
    assert morph.place(3, control=0.0)[:3] == (0, 1, 0.0)
    i, j, t, b = morph.place(3, control=1.0 / 3.0, snap=0.0)
    assert (i, j) == (1, 2) and t < 1e-9 and b < 1e-6
    i, j, t, b = morph.place(2, control=0.25, snap=0.0)             # two models: 0.5 is the other one, 1 is home again
    assert (i, j) == (0, 1) and abs(t - 0.5) < 1e-9 and abs(b - 1.0) < 1e-9
    assert morph.place(2, control=0.25, travel=0.5, snap=0.0)[:2] == (1, 0)
    i, j, t, b = morph.place(2, pos=1.0, control=0.7, travel=9.0)   # a transition: its own progress only
    assert (i, j, t) == (0, 1, 1.0) and b == 0.0
    assert morph.place(2, pos=0.5, snap=1.0)[2] > 0.9               # snap: halfway in time is nearly there


def test_parse_accepts_a_chain_or_a_transition_and_refuses_the_rest():
    ok = morph.parse(dict(models=["model:a", "model:b"], pos=0.25, mode=2, back=dict(uid=7, clip_id="model:a")))
    assert ok == dict(models=["model:a", "model:b"], pos=0.25, mode=2, back=dict(uid=7, clip_id="model:a"))
    assert morph.parse(dict(models=["model:a", "model:b", "model:c"])) == dict(models=["model:a", "model:b", "model:c"],
                                                                                pos=None, mode=None, back=None)
    assert morph.parse(dict(models=["model:a", "model:b"], pos=9.0))["pos"] == 1.0
    assert morph.parse(dict(models=["model:a", "model:b"], mode=9))["mode"] is None
    for bad in (None, 3, {}, dict(models=["model:a"]), dict(models=["model:a"] * (morph.MAX + 2)), dict(models=["a", 3]),
                dict(models=["model:a", "model:b"], pos=float("nan")), dict(models=["model:a", "model:b"], pos="x")):
        assert morph.parse(bad) is None


def test_blend_values_glides_numbers_switches_halfway_and_keeps_the_morph_controls():
    params = fx.MODEL["params"]
    a = {q.name: q.default for q in params}
    b = dict(a, size=1.85, hue=0.05, own_colors=1, copies=6, morph_mode=3, morph_lines=1.0)
    a.update(hue=0.95, morph_mode=1, morph_lines=0.0)
    assert morph.blend_values(a, b, 0.0, params, keep=morph.CONTROLS)["size"] == a["size"]
    assert morph.blend_values(a, b, 1.0, params, keep=morph.CONTROLS) == b
    mid = morph.blend_values(a, b, 0.5, params, keep=morph.CONTROLS)
    assert abs(mid["size"] - (a["size"] + 1.85) / 2) < 1e-9
    assert min(mid["hue"], 1.0 - mid["hue"]) < 1e-9                 # 0.95 to 0.05 goes through 1.0, the short way
    assert mid["own_colors"] == 1 and mid["copies"] == 6            # switches change halfway
    early = morph.blend_values(a, b, 0.4, params, keep=morph.CONTROLS)
    assert early["own_colors"] == 0 and early["copies"] == 1
    assert early["morph_mode"] == 3 and early["morph_lines"] == 1.0          # the incoming clip says how it morphs
    assert a["size"] < morph.blend_values(a, b, 0.1, params)["size"] < a["size"] + 0.1 * (1.85 - a["size"])   # eased in


def test_the_morph_controls_are_appended_to_the_model_bank_and_do_nothing_by_default():
    names = [q.name for q in fx.MODEL["params"]]
    assert tuple(names[-len(morph.CONTROLS):]) == morph.CONTROLS    # the bank is append-only
    assert names[names.index("morph") - 1] == "skin_floor"          # after the bank as it was when they were merged in
    by = {q.name: q for q in fx.MODEL["params"]}
    assert (by["morph"].lo, by["morph"].hi, by["morph"].default, by["morph"].wrap) == (0, 1, 0.0, True)
    assert by["morph_speed"].default == 0.0
    assert (by["morph_mode"].lo, by["morph_mode"].hi, by["morph_mode"].kind) == (0, len(morph.MODES) - 1, "int")
    for n in morph.CONTROLS[3:]:
        assert (by[n].lo, by[n].hi) == (0, 1) and 0.0 <= by[n].default <= 1.0


def test_members_is_the_cells_model_and_its_chain():
    class S:
        clip_id, morph = "model:a", ["model:b", "model:c"]
    assert morph.members(S) == ["model:a", "model:b", "model:c"]
    S.morph = None
    assert morph.members(S) is None
    S.morph, S.clip_id = ["model:b"], "gen:noise"
    assert morph.members(S) is None


# ---------------------------------------------------------------- the numbers the shaders take (no graphics card)
def _vals(**kw):
    return dict({q.name: q.default for q in fx.MODEL["params"]}, **kw)


def test_uniforms_fade_the_sound_out_at_the_ends_of_a_transition_but_keep_a_little_on_a_chain():
    from stage.render import morphs
    loud = dict(low=1.0, high=1.0)
    u = morphs.uniforms(_vals(morph_wave=1.0, morph_shiver=1.0), dict(t=0.0, bump=0.0, transition=True, **loud))
    assert u["m_wave"] == 0.0 and u["m_shiver"] == 0.0             # a transition starts as the model itself
    u = morphs.uniforms(_vals(morph_wave=1.0, morph_shiver=1.0), dict(t=0.5, bump=1.0, transition=True, **loud))
    assert u["m_wave"] == 1.0 and u["m_shiver"] == 1.0
    u = morphs.uniforms(_vals(morph_wave=1.0, morph_shiver=1.0), dict(t=0.0, bump=0.0, **loud))
    assert 0.2 < u["m_wave"] < 0.5 and 0.2 < u["m_shiver"] < 0.5
    u = morphs.uniforms(_vals(morph_wave=1.0, morph_shiver=1.0), dict(t=0.5, bump=1.0, low=0.0, high=0.0))
    assert u["m_wave"] == 0.0 and u["m_shiver"] == 0.0             # no sound, no waves


def test_uniforms_take_the_mode_from_the_transition_else_from_the_clip_and_clamp_everything():
    from stage.render import morphs
    assert morphs.uniforms(_vals(morph_mode=2), dict(t=0.2, bump=0.5))["m_mode"] == 2
    assert morphs.uniforms(_vals(morph_mode=2), dict(t=0.2, bump=0.5, mode=3))["m_mode"] == 3
    u = morphs.uniforms(_vals(morph_mode=9, morph_flow=7.0, morph_lines=-2.0, copies=40, spread=9.0), dict(t=0.2, bump=5.0))
    assert u["m_mode"] == 3 and u["m_flow"] == 1.0 and u["m_lines"] == 0.0 and u["m_copies"] == 12 and u["m_spread"] == 2.0
    assert u["m_bump"] == 1.0
    one = morphs.uniforms(_vals(copies=1, spread=1.5), dict(t=0.0, bump=0.0))
    assert one["m_spread"] == 0.0 and one["m_grow"] == 1.0         # one copy: spread does nothing
    many = morphs.uniforms(_vals(copies=5, spread=1.0), dict(t=0.0, bump=0.0))
    assert many["m_rad"] * many["m_grow"] >= 1.2 + 0.6             # the ball that is marched holds every copy


def test_the_dive_moves_the_view_in_but_never_into_the_form():
    import numpy as np
    from stage.render import models, morphs
    view = models.model_view(0.3, 0.1, 0.85)
    assert morphs.dive(view, _vals(morph_dive=0.0), 1.0, 0.85) is view
    assert morphs.dive(view, _vals(morph_dive=1.0), 0.0, 0.85) is view
    v = morphs.dive(view, _vals(morph_dive=1.0), 1.0, 0.85)
    assert abs(-v[2, 3] - models.DIST * (1.0 - morphs.DIVE)) < 1e-5 and np.array_equal(v[:3, :3], view[:3, :3])
    big = models.model_view(0.0, 0.0, 3.0)
    assert -morphs.dive(big, _vals(morph_dive=1.0, size=3.0), 1.0, 3.0)[2, 3] >= models.DIST - 1e-6     # too big to go closer
