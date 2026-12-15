"""3D scenes in the engine (no GL): the scene controls in the model bank, the slot option `scene` (up to three more
models sharing the cell's 3D space), the `slot_scene` command, saving, NEXT, undo, Randomize and the agents."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_stage_engine import comp, env, errors, run, send  # noqa: E402,F401  (env is a fixture)
from test_stage_meshes import cube_glb  # noqa: E402

from stage import effects as fx  # noqa: E402

SCENE = ("scene_bounce", "scene_kick", "scene_drift")


@pytest.fixture
def models(env):
    d = env.root / "models"
    d.mkdir()
    for n in ("cube", "ring_2", "box3", "box4", "box5"):
        (d / f"{n}.glb").write_bytes(cube_glb())
    return d


def _model_cell(env, column=0):
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=column, model="cube"))
    assert errors(env) == []


def scene_of(env, column=0):
    return comp(env)["decks"][0]["slots"][f"0:{column}"].get("scene")


# ---------------------------------------------------------------- the bank
def test_the_scene_controls_are_appended_after_turn_and_range_0_to_1():
    names = [p.name for p in fx.MODEL["params"]]
    i = names.index("turn")
    assert tuple(names[i + 1:i + 1 + len(SCENE)]) == SCENE
    by = {p.name: p for p in fx.MODEL["params"]}
    assert [(by[n].lo, by[n].hi) for n in SCENE] == [(0, 1)] * 3
    assert (by["scene_bounce"].default, by["scene_kick"].default, by["scene_drift"].default) == (0.0, 0.5, 0.3)   # phase through
    assert names[names.index("scene_glow") + 1] == "scene_phase" and (by["scene_phase"].lo, by["scene_phase"].hi,
                                                                       by["scene_phase"].default) == (0, 1, 0)


def test_the_assistant_knows_what_the_scene_controls_mean():
    from stage import assistant as a
    manual = a.build_manual()
    for n in SCENE + ("scene_glow", "scene_phase"):
        assert a.meaning(n, "model"), n
        assert n in manual, n
    assert "slot_scene" in a.COMMANDS


# ---------------------------------------------------------------- the slot option
def test_slot_scene_adds_models_and_an_empty_list_or_null_takes_them_off(env, models):
    _model_cell(env)
    send(env, dict(cmd="slot_scene", deck=0, layer=0, column=0, models=["ring_2", "model:box3"]))
    assert errors(env) == [] and scene_of(env) == ["model:ring_2", "model:box3"]
    for clear in ([], None):
        send(env, dict(cmd="slot_scene", deck=0, layer=0, column=0, models=["ring_2"]))
        send(env, dict(cmd="slot_scene", deck=0, layer=0, column=0, models=clear))
        assert errors(env) == [] and scene_of(env) is None


def test_the_same_model_may_come_twice(env, models):
    _model_cell(env)
    send(env, dict(cmd="slot_scene", deck=0, layer=0, column=0, models=["cube", "cube"]))
    assert errors(env) == [] and scene_of(env) == ["model:cube", "model:cube"]


@pytest.mark.parametrize("bad, why", [(["nope"], "no model"), (["../x"], "model name"), ([7], "model name"),
                                      (["ring_2", "box3", "box4", "box5"], "at most 3"), ("cube", "list"),
                                      (["gen:noise"], "model name")])
def test_slot_scene_refuses_a_missing_file_a_bad_name_or_too_many(env, models, bad, why):
    _model_cell(env)
    (i,) = send(env, dict(cmd="slot_scene", deck=0, layer=0, column=0, models=bad))
    assert errors(env)[-1]["id"] == i and errors(env)[-1]["cmd"] == "slot_scene", errors(env)
    assert why in errors(env)[-1]["error"]
    assert scene_of(env) is None


def test_slot_scene_is_only_for_a_model(env, models):
    send(env, dict(cmd="slot_from_generator", deck=0, layer=0, column=1, generator="noise"))
    send(env, dict(cmd="slot_scene", deck=0, layer=0, column=1, models=["cube"]))
    assert errors(env)[-1]["cmd"] == "slot_scene" and "3D model" in errors(env)[-1]["error"]


def test_slot_opts_checks_a_scene_too():
    from stage.model import ClipSlot, _clean_scene
    s = ClipSlot(dict(id="model:cube", name="x", beats=4, frames=1, fps=60))
    assert _clean_scene(["model:a", "model:b"], s) == ["model:a", "model:b"]
    assert _clean_scene([], s) is None and _clean_scene(None, s) is None
    with pytest.raises(ValueError):
        _clean_scene(["model:a"] * 4, s)
    with pytest.raises(ValueError):
        _clean_scene(["a"], s)                         # an id here (the command takes names)
    g = ClipSlot(dict(id="gen:noise", name="x", beats=4, frames=1, fps=60))
    with pytest.raises(ValueError):
        _clean_scene(["model:a"], g)


def test_a_scene_is_undone_saved_and_loaded(env, models):
    from test_stage_engine import load
    _model_cell(env)
    send(env, dict(cmd="slot_scene", deck=0, layer=0, column=0, models=["ring_2"]))
    send(env, dict(cmd="undo"))
    assert env.comp.slot(0, 0, 0).scene is None
    send(env, dict(cmd="redo"))
    assert env.comp.slot(0, 0, 0).scene == ["model:ring_2"]
    send(env, dict(cmd="set", path="clip/0/0/0/gen/scene_bounce", value=0.0))
    send(env, dict(cmd="show_save", name="scened"))
    env.flush()
    send(env, dict(cmd="show_new"))
    load(env, "scened")
    s = env.comp.slot(0, 0, 0)
    assert s.scene == ["model:ring_2"] and s.gen.base("scene_bounce") == 0.0


def test_an_old_show_without_scenes_loads_and_a_broken_scene_in_a_file_is_dropped():
    from stage.model import ClipSlot
    raw = ClipSlot(dict(id="model:cube", name="x", beats=4, frames=1, fps=60)).to_json()
    raw.pop("scene")
    assert ClipSlot.from_json(raw).scene is None
    raw["scene"] = ["model:a"] * 9
    assert ClipSlot.from_json(raw).scene is None


def test_a_scene_on_a_playing_model_waits_in_next_until_go(env, models):
    _model_cell(env)
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=2)
    send(env, dict(cmd="slot_scene", deck=0, layer=0, column=0, models=["ring_2"], adjust="next"))
    assert errors(env) == [] and scene_of(env) is None
    nxt = json.loads(env.structure()[1])["next"]
    assert nxt["slots"][0]["slot"]["scene"] == ["model:ring_2"]
    send(env, dict(cmd="adjust_commit"))
    assert scene_of(env) == ["model:ring_2"]


def test_randomize_leaves_the_scene_controls_to_the_operator(env, models):
    _model_cell(env)
    chosen = dict(scene_bounce=0.7, scene_kick=0.9, scene_drift=0.05, scene_glow=0.4, scene_phase=0.6)
    for k, v in chosen.items():
        send(env, dict(cmd="set", path=f"clip/0/0/0/gen/{k}", value=v))
    for seed in range(20):
        send(env, dict(cmd="slot_randomize_gen", deck=0, layer=0, column=0, seed=seed))
        g = env.comp.slot(0, 0, 0).gen
        for k, v in chosen.items():
            assert g.base(k) == v, (seed, k)


def test_agents_may_set_a_scene_on_a_cell():
    from stage import mcp_server as ms
    assert "slot_scene" in ms._CELL_CMDS and "slot_scene" not in ms._FILL_CMDS


# ---------------------------------------------------------------- the transport: one simulation per playing clip
def _scene_draw(plan, key="layers"):
    ds = [d for lay in plan[key] for d in lay["draws"] if d.get("clip_id") == "model:cube"]
    return ds[-1].get("scene") if ds else None              # the incoming play is drawn last in a transition


def _launch_scene(env):
    _model_cell(env)
    send(env, dict(cmd="slot_scene", deck=0, layer=0, column=0, models=["ring_2", "box3"]))
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=2)


def test_the_plan_carries_the_members_and_where_they_are(env, models):
    from stage import scene_physics as sp
    _launch_scene(env)
    sc = _scene_draw(run(env, 1))
    assert sc["models"] == ["model:cube", "model:ring_2", "model:box3"]
    assert len(sc["at"]) == 3
    for x, y, z, r, fade in sc["at"]:
        assert abs(x) <= sp.ASPECT and abs(y) <= 1.0 and r == pytest.approx(sp.radius(0.85)) and fade == 0.0


def test_a_model_without_a_scene_has_no_scene_in_the_plan(env, models):
    _model_cell(env)
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=2)
    assert _scene_draw(run(env, 1)) is None


def test_the_members_move_with_the_beat_and_a_kick_pushes_them(env, models):
    _launch_scene(env)
    send(env, dict(cmd="set", path="clip/0/0/0/gen/scene_drift", value=0.0))
    a = _scene_draw(run(env, 120))["at"]                              # drift 0: they settle
    b = _scene_draw(run(env, 30))["at"]
    assert max(abs(p - q) for m, n in zip(a, b) for p, q in zip(m, n)) < 1e-3
    env.an.f["kick_n"] = env.an.f.get("kick_n", 0.0) + 1.0
    run(env, 1)
    c = _scene_draw(run(env, 30))["at"]
    assert max(abs(p - q) for m, n in zip(b, c) for p, q in zip(m[:3], n[:3])) > 0.05


def test_a_relaunch_starts_the_scene_again_from_the_same_layout(env, models):
    from stage import scene_physics as sp
    _launch_scene(env)
    first = _scene_draw(run(env, 1))["at"]
    run(env, 200)
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=1)
    again = _scene_draw(run(env, 1))["at"]
    start = sp.layout(3, env.comp.slot(0, 0, 0).uid, 0.85)
    for got in (first, again):
        assert max(abs(p - q) for m, n in zip(got, start) for p, q in zip(m[:4], n)) < 0.05


def test_a_cued_scene_shows_its_starting_layout_in_the_preview(env, models):
    from stage import scene_physics as sp
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=1, model="cube"))
    send(env, dict(cmd="slot_scene", deck=0, layer=0, column=1, models=["ring_2"]))
    send(env, dict(cmd="cue_cell", deck=0, layer=0, column=1))
    sc = _scene_draw(run(env, 1), "preview")
    assert sc["models"] == ["model:cube", "model:ring_2"]
    assert [p[:4] for p in sc["at"]] == [list(p) for p in sp.layout(2, env.comp.slot(0, 0, 1).uid, 0.85)]


def test_scene_phase_dissolves_the_members_in_turn_with_the_beat(env, models):
    from stage import scene_physics as sp
    _launch_scene(env)
    send(env, dict(cmd="set", path="clip/0/0/0/gen/scene_phase", value=1.0))
    seen = [0.0, 0.0, 0.0]
    for _ in range(int(sp.PHASE_BEATS * 30) + 10):                  # 120 bpm: 30 frames a beat
        at = _scene_draw(run(env, 1))["at"]
        assert sum(1 for m in at if m[4] > 0.5) <= 1
        seen = [max(a, m[4]) for a, m in zip(seen, at)]
    assert min(seen) > 0.9                                         # each one went nearly all the way


def test_the_scene_presets_are_ready_made_and_easy(env, models):
    assert fx.meta()["model"]["presets"] == fx.GEN_PRESETS["model"]
    presets = [p for p in fx.GEN_PRESETS["model"] if p["id"].startswith("scene_")]     # the close flights follow them
    assert 4 <= len(presets) <= 8 and fx.GEN_PRESETS["model"][:len(presets)] == presets
    names = {p.name for p in fx.MODEL["params"]}
    for pr in presets:
        assert set(pr["values"]) <= names and pr["label"]
    assert sum(1 for pr in presets if pr["values"].get("scene_bounce", 0.0) == 0.0) > len(presets) / 2   # mostly phasing
    _model_cell(env)
    send(env, dict(cmd="slot_gen_preset", deck=0, layer=0, column=0, preset=presets[1]["id"]))
    assert errors(env) == []
    g = env.comp.slot(0, 0, 0).gen
    for k, v in presets[1]["values"].items():
        assert g.base(k) == pytest.approx(v), k


# ---------------------------------------------------------------- pause and stall

def test_kicks_while_the_beat_stands_still_do_not_pile_up_into_a_burst():
    from stage import scene_physics as sp
    sim, vals = sp.SceneSim(4, 3), dict(size=0.85, scene_kick=1.0, scene_drift=0.3)
    sim.advance(0.0, vals, 0)
    sim.advance(1.0, vals, 0)
    for k in range(1, 121):                                       # tempo paused at beat 1: the music goes on
        sim.advance(1.0, vals, k)
    assert max(sum(c * c for c in v) ** 0.5 for v in sim.v) < 2.0
    before = sim.kicks
    sim.advance(1.1, vals, 121)                                   # playing again: the next kick counts
    assert sim.kicks == before + 1


def test_catching_up_after_a_stall_is_at_most_a_quarter_beat():
    from stage import scene_physics as sp
    assert sp.MAX_CATCHUP == sp.STEPS_PER_BEAT // 4
