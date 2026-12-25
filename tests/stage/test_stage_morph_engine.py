"""3D morphs in the engine (no GL): the slot option `morph` and `slot_morph`, the transition kinds, the one merged draw
of a morph transition, saving, NEXT, undo, Randomize, the agents and the session log."""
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
from stage import model as md  # noqa: E402
from stage import morph  # noqa: E402

CLIP = dict(id="loop_a", name="a", beats=4, frames=8, fps=30)


@pytest.fixture
def models(env):
    d = env.root / "models"
    d.mkdir()
    for n in ("cube", "ring_2", "box3", "box4", "box5", "box6"):
        (d / f"{n}.glb").write_bytes(cube_glb())
    return d


def cell(env, column=0, model="cube", layer=0):
    send(env, dict(cmd="slot_from_model", deck=0, layer=layer, column=column, model=model))
    assert errors(env) == []


def chain_of(env, column=0):
    return comp(env)["decks"][0]["slots"][f"0:{column}"].get("morph")


def draws(plan, key="layers", layer=0):
    return [d for lay in plan[key] if lay["layer"] == layer for d in lay["draws"]]


# ---------------------------------------------------------------- the chain
def test_slot_morph_sets_a_chain_and_an_empty_list_or_null_takes_it_off(env, models):
    cell(env)
    send(env, dict(cmd="slot_morph", deck=0, layer=0, column=0, models=["ring_2", "model:box3"]))
    assert errors(env) == [] and chain_of(env) == ["model:ring_2", "model:box3"]
    for clear in ([], None):
        send(env, dict(cmd="slot_morph", deck=0, layer=0, column=0, models=["ring_2"]))
        send(env, dict(cmd="slot_morph", deck=0, layer=0, column=0, models=clear))
        assert errors(env) == [] and chain_of(env) is None


@pytest.mark.parametrize("bad,why", [(["nope"], "no model"), (["Bad Name"], "lower case"),
                                     (["cube"] * (md.MORPH_MAX + 1), "at most"), ("cube", "list")])
def test_slot_morph_refuses_a_missing_file_a_bad_name_or_too_many(env, models, bad, why):
    cell(env)
    (i,) = send(env, dict(cmd="slot_morph", deck=0, layer=0, column=0, models=bad))
    assert errors(env)[-1]["id"] == i and errors(env)[-1]["cmd"] == "slot_morph", errors(env)
    assert why in errors(env)[-1]["error"] and chain_of(env) is None


def test_slot_morph_is_only_for_a_model_and_four_more_at_most(env, models):
    assert md.MORPH_MAX == morph.MAX == 4
    cell(env)
    send(env, dict(cmd="slot_morph", deck=0, layer=0, column=0, models=["ring_2", "box3", "box4", "box5"]))
    assert len(chain_of(env)) == 4
    send(env, dict(cmd="slot_set", deck=0, layer=0, column=1, clip=CLIP))
    send(env, dict(cmd="slot_morph", deck=0, layer=0, column=1, models=["cube"]))
    assert errors(env)[-1]["cmd"] == "slot_morph" and "3D model" in errors(env)[-1]["error"]


def test_a_chain_is_undone_saved_and_loaded_and_an_old_show_has_none(env, models):
    from test_stage_engine import load
    cell(env)
    send(env, dict(cmd="slot_morph", deck=0, layer=0, column=0, models=["ring_2"]))
    send(env, dict(cmd="undo"))
    assert env.comp.slot(0, 0, 0).morph is None
    send(env, dict(cmd="redo"))
    send(env, dict(cmd="set", path="clip/0/0/0/gen/morph_mode", value=3))
    send(env, dict(cmd="show_save", name="morphed"))
    env.flush()
    send(env, dict(cmd="show_new"))
    load(env, "morphed")
    s = env.comp.slot(0, 0, 0)
    assert s.morph == ["model:ring_2"] and s.gen.base("morph_mode") == 3
    raw = md.ClipSlot(dict(id="model:cube", name="x", beats=4, frames=1, fps=60)).to_json()
    raw.pop("morph")
    for k in morph.CONTROLS:                                       # a show saved before morphs existed
        (raw.get("gen") or {}).get("values", {}).pop(k, None)
    old = md.ClipSlot.from_json(raw)
    assert old.morph is None and old.gen.base("morph") == 0.0 and old.gen.base("morph_speed") == 0.0
    raw["morph"] = ["model:a"] * 9
    assert md.ClipSlot.from_json(raw).morph is None


def test_a_chain_on_a_playing_model_waits_in_next_until_go(env, models):
    cell(env)
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=2)
    send(env, dict(cmd="slot_morph", deck=0, layer=0, column=0, models=["ring_2"], adjust="next"))
    assert errors(env) == [] and chain_of(env) is None
    assert json.loads(env.structure()[1])["next"]["slots"][0]["slot"]["morph"] == ["model:ring_2"]
    send(env, dict(cmd="adjust_commit"))
    assert chain_of(env) == ["model:ring_2"]


def test_randomize_leaves_the_morph_controls_to_the_operator(env, models):
    cell(env)
    chosen = dict(morph=0.3, morph_speed=1.5, morph_mode=2, morph_snap=0.2, morph_flow=0.9, morph_lines=0.1,
                  morph_color=0.8, morph_dive=0.7, morph_wave=0.2, morph_shiver=0.9)
    for k, v in chosen.items():
        send(env, dict(cmd="set", path=f"clip/0/0/0/gen/{k}", value=v))
    for seed in range(12):
        send(env, dict(cmd="slot_randomize_gen", deck=0, layer=0, column=0, seed=seed))
        g = env.comp.slot(0, 0, 0).gen
        assert {k: g.base(k) for k in chosen} == chosen, seed


def test_agents_and_the_assistant_know_the_command_and_the_controls():
    from stage import assistant as a
    from stage import mcp_server as ms
    assert "slot_morph" in ms._CELL_CMDS and "slot_morph" not in ms._FILL_CMDS and "slot_morph" in a.COMMANDS
    text = json.dumps(a.__dict__.get("_CTL_HELP", None) or [v for v in a.__dict__.values() if isinstance(v, dict) and "scene_bounce" in v][0])
    for n in morph.CONTROLS:
        assert f'"{n}"' in text, n


def test_the_morph_controls_can_be_driven_like_any_control(env, models):
    cell(env)
    send(env, dict(cmd="slot_morph", deck=0, layer=0, column=0, models=["ring_2"]))
    send(env, dict(cmd="driver_add", path="clip/0/0/0/gen/morph", spec=dict(kind="lfo")))
    assert errors(env) == []
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=2)
    seen = {round(draws(run(env, 7))[-1]["gen"]["morph"], 2) for _ in range(12)}
    assert len(seen) > 3


# ---------------------------------------------------------------- the transport: chains
def test_a_playing_chain_is_in_the_plan_with_its_own_model_first(env, models):
    cell(env)
    send(env, dict(cmd="slot_morph", deck=0, layer=0, column=0, models=["ring_2", "box3"]))
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=2)
    d = draws(run(env, 1))[-1]
    assert d["morph"] == dict(models=["model:cube", "model:ring_2", "model:box3"])
    assert d["morph_warm"] == ["model:cube", "model:ring_2", "model:box3"]
    assert morph.parse(d["morph"])["pos"] is None


def test_a_model_without_a_chain_has_no_morph_in_the_plan_and_asks_for_no_field(env, models):
    cell(env)
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=2)
    d = draws(run(env, 1))[-1]
    assert "morph" not in d and "morph_warm" not in d


def test_a_cued_chain_shows_in_the_preview(env, models):
    cell(env, 1)
    send(env, dict(cmd="slot_morph", deck=0, layer=0, column=1, models=["ring_2"]))
    send(env, dict(cmd="cue_cell", deck=0, layer=0, column=1))
    d = draws(run(env, 1), "preview")[-1]
    assert d["morph"] == dict(models=["model:cube", "model:ring_2"]) and d["morph_warm"] == ["model:cube", "model:ring_2"]


# ---------------------------------------------------------------- the transport: transitions
def test_the_transition_kinds_are_known_and_the_old_ones_keep_their_places():
    assert md.TRANSITIONS[:7] == ("cut", "fade", "iris", "aperture", "dive", "morph", "soup")
    assert set(morph.KINDS) == set(md.TRANSITIONS[7:]) - {"blocks"} and morph.KINDS["morph3d"] is None
    assert [morph.KINDS[k] for k in ("melt3d", "unfold3d", "evert3d")] == [1, 2, 3]
    assert md.clean_transition(dict(kind="evert3d", beats=4))["kind"] == "evert3d"


def _two_models(env, kind="morph3d", beats=2.0):
    cell(env, 0, "cube")
    cell(env, 1, "ring_2")
    send(env, dict(cmd="set", path="clip/0/0/0/gen/size", value=0.5))
    send(env, dict(cmd="set", path="clip/0/0/1/gen/size", value=1.5))
    send(env, dict(cmd="set", path="clip/0/0/1/gen/morph_mode", value=1))
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now", transition=dict(kind="cut")), frames=3)
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=1, unit="now", transition=dict(kind=kind, beats=beats)), frames=1)


def test_a_morph_between_two_models_is_one_draw_that_carries_both(env, models):
    _two_models(env)
    seen = []
    for _ in range(70):                                           # 2 beats at 120 bpm are 60 frames
        ds = draws(run(env, 1))
        assert len(ds) == 1, "never two pictures over each other: no cross-fade"
        seen.append(ds[0])
    mid = [d for d in seen if "morph" in d and d["morph"].get("pos") is not None]
    assert 50 <= len(mid) <= 60
    m = mid[0]["morph"]
    assert m["models"] == ["model:cube", "model:ring_2"] and m["mode"] is None and m["back"] == dict(clip_id="model:cube")
    assert mid[0]["clip_id"] == "model:ring_2" and mid[0]["reveal"] is None and mid[0]["opacity"] == 1.0
    pos = [d["morph"]["pos"] for d in mid]
    assert pos == sorted(pos) and pos[0] < 0.1 and pos[-1] > 0.9
    sizes = [d["gen"]["size"] for d in mid]
    assert sizes == sorted(sizes) and sizes[0] < 0.6 and sizes[-1] > 1.4          # the look glides across
    assert all(d["gen"]["morph_mode"] == 1 for d in mid)           # the incoming clip says how it morphs
    after = seen[-1]
    assert "morph" not in after and after["clip_id"] == "model:ring_2" and after["gen"]["size"] == 1.5
    assert morph.parse(m) is not None


@pytest.mark.parametrize("kind,mode", [("melt3d", 1), ("unfold3d", 2), ("evert3d", 3)])
def test_the_named_kinds_force_their_mode(env, models, kind, mode):
    _two_models(env, kind)
    assert draws(run(env, 5))[0]["morph"]["mode"] == mode


def test_between_a_model_and_a_loop_it_is_a_fade_and_a_stop_is_a_fade(env, models):
    cell(env, 0, "cube")
    send(env, dict(cmd="slot_set", deck=0, layer=0, column=1, clip=CLIP))
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now", transition=dict(kind="cut")), frames=3)
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=1, unit="now", transition=dict(kind="morph3d", beats=2)), frames=1)
    ds = draws(run(env, 15))
    assert len(ds) == 2 and all("morph" not in d and d["reveal"] is None for d in ds)
    assert ds[0]["opacity"] + ds[1]["opacity"] == pytest.approx(1.0) and 0.1 < ds[1]["opacity"] < 0.9
    run(env, 60)
    send(env, dict(cmd="stop_layer", layer=0, unit="now", transition=dict(kind="evert3d", beats=2)), frames=1)
    ds = draws(run(env, 15))
    assert len(ds) == 1 and ds[0]["reveal"] is None and 0.1 < ds[0]["opacity"] < 0.9


def test_a_layer_set_to_morph_asks_for_the_fields_of_its_rows_models_before_they_are_needed(env, models):
    cell(env, 0, "cube")
    cell(env, 1, "ring_2")
    cell(env, 3, "box3")
    send(env, dict(cmd="slot_set", deck=0, layer=0, column=2, clip=CLIP))
    send(env, dict(cmd="layer_set", layer=0, transition=dict(kind="melt3d", beats=4)))
    assert errors(env) == []
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now", transition=dict(kind="cut")), frames=3)
    assert draws(run(env, 1))[-1]["morph_warm"] == ["model:cube", "model:ring_2", "model:box3"]


def test_leaving_a_chain_morphs_from_the_form_it_is_nearest(env, models):
    cell(env, 0, "cube")
    cell(env, 1, "box4")
    send(env, dict(cmd="slot_morph", deck=0, layer=0, column=0, models=["ring_2", "box3"]))
    send(env, dict(cmd="set", path="clip/0/0/0/gen/morph", value=0.4))         # 0.4 x 3 forms = 1.2: nearest ring_2
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now", transition=dict(kind="cut")), frames=3)
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=1, unit="now", transition=dict(kind="morph3d", beats=2)), frames=1)
    assert draws(run(env, 5))[0]["morph"]["models"] == ["model:ring_2", "model:box4"]


def test_the_session_log_records_the_morph_commands(env, models, tmp_path):
    from stage import obs
    log = obs.SessionLog(tmp_path / "sessions", thread=False)
    env.attach_obs(log)
    cell(env)
    send(env, dict(cmd="slot_morph", deck=0, layer=0, column=0, models=["ring_2"]))
    send(env, dict(cmd="set", path="clip/0/0/0/gen/morph", value=0.25))
    send(env, dict(cmd="layer_set", layer=0, transition=dict(kind="evert3d", beats=4)))
    log.pump() if hasattr(log, "pump") else None
    log.close()
    text = "".join(f.read_text(encoding="utf-8") for f in (tmp_path / "sessions").rglob("*.jsonl"))
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    cmds = [r["cmd"] for r in rows if r.get("kind") == "cmd" and r.get("ok") is True]
    assert any(c.get("cmd") == "slot_morph" and c.get("models") == ["ring_2"] for c in cmds), cmds
    assert any(c.get("cmd") == "set" and c.get("path") == "clip/0/0/0/gen/morph" for c in cmds)
    assert any(c.get("cmd") == "layer_set" and (c.get("transition") or {}).get("kind") == "evert3d" for c in cmds)


# ---------------------------------------------------------------- presets and the Full show
def test_the_morph_presets_are_ready_made(env, models):
    presets = [p for p in fx.GEN_PRESETS["model"] if p["id"].startswith("morph_")]
    names = {p.name for p in fx.MODEL["params"]}
    assert len(presets) == 11 and {p["values"].get("morph_mode") for p in presets} >= set(range(10))   # the four perception ones came after
    for pr in presets:
        assert set(pr["values"]) <= names and pr["label"].startswith("Morph")
    cell(env)
    send(env, dict(cmd="slot_gen_preset", deck=0, layer=0, column=0, preset="morph_evert"))
    assert errors(env) == [] and env.comp.slot(0, 0, 0).gen.base("morph_mode") == 3


def _pilot_with(playing_id, next_id, style="flow", morph=True):
    from stage import showpilot as sp
    p = sp.ShowPilot(seed=1)
    p.style, p.morph = style, morph
    p._grid_now = ({0: 0}, {(0, 0): dict(id=playing_id), (0, 1): dict(id=next_id)})
    return p


def test_the_full_show_morphs_when_a_model_follows_a_model_and_fades_otherwise():
    from stage import showpilot as sp
    assert _pilot_with("model:a", "model:b")._morphs_into([[0, 1]])
    assert not _pilot_with("model:a", "loop_x")._morphs_into([[0, 1]])
    assert not _pilot_with("loop_x", "model:b")._morphs_into([[0, 1]])
    assert not _pilot_with("model:a", "model:a")._morphs_into([[0, 1]])            # the same model: nothing to re-form
    assert not _pilot_with("model:a", "model:b", morph=False)._morphs_into([[0, 1]])
    for style, (kinds, beats) in sp.MORPH_TRANSITION.items():
        assert set(kinds) <= set(morph.KINDS) and beats >= 2 * sp.TRANSITION[style]["beats"] and style in sp.STYLES
    assert sp.clean_config(dict(on=True, morph=False))["morph"] is False
    with pytest.raises(ValueError):
        sp.clean_config(dict(on=True, morph="yes"))
    assert sp.ShowPilot(seed=1).morph is True


@pytest.mark.parametrize("kind,mode", [("hollow3d", 4), ("flat3d", 5), ("pivot3d", 6), ("nest3d", 7)])
def test_the_perception_kinds_ride_the_same_path(env, models, kind, mode):
    """The second family (stage.morph.percept_plan) is launched like the first: one draw carrying both models and the
    kind's mode while two model clips change over."""
    assert kind in md.TRANSITIONS and morph.KINDS[kind] == mode
    _two_models(env, kind=kind)
    seen = [draws(run(env, 1)) for _ in range(30)]
    assert all(len(ds) == 1 for ds in seen)
    mid = [ds[0]["morph"] for ds in seen if ds[0].get("morph") and ds[0]["morph"].get("pos") is not None]
    assert len(mid) > 20 and all(m["mode"] == mode and m["models"] == ["model:cube", "model:ring_2"] for m in mid)
    assert errors(env) == []


def test_the_full_show_gives_pivot_and_nest_at_least_eight_beats():
    """DESIGN.md "Perception morphs": shorter, the pivot and the nest come near the flash rule. The styles' own lengths
    (4 beats in flow, 2 at a peak) stay for the other kinds."""
    from stage import showpilot as sp
    assert sp.MORPH_MIN_BEATS == 8 and set(sp.MORPH_SLOW) == {"pivot3d", "nest3d"}
    for style, (kinds, beats) in sp.MORPH_TRANSITION.items():
        for n in range(3 * len(kinds)):
            tr = sp.morph_transition(style, n)
            assert tr["kind"] == kinds[n % len(kinds)]
            assert tr["beats"] == (max(beats, 8) if tr["kind"] in ("pivot3d", "nest3d") else beats), (style, tr)
    assert {sp.morph_transition("peak", n)["kind"] for n in range(10)} >= {"pivot3d", "nest3d"}     # they are still used
