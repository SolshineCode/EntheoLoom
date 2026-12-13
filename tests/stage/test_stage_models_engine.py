"""3D model clips in the engine, the safety check, the server and the MCP rules (no GL)."""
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


@pytest.fixture
def models(env):
    d = env.root / "models"
    d.mkdir()
    (d / "cube.glb").write_bytes(cube_glb())
    (d / "ring_2.glb").write_bytes(cube_glb())
    return d


def test_the_models_folder_is_the_librarys_models_folder(env):
    assert env.models_dir == env.root / "models"


def test_list_models_lists_the_glb_files(env, models):
    assert [m["id"] for m in env.list_models()] == ["model:cube", "model:ring_2"]
    assert env.list_models()[0]["name"] == "cube"


def test_slot_from_model_fills_a_cell_with_the_model_and_its_controls(env, models):
    send(env, dict(cmd="slot_from_model", deck=0, layer=1, column=2, model="cube", g=3))
    assert errors(env) == []
    slot = comp(env)["decks"][0]["slots"]["1:2"]
    assert slot["clip"]["id"] == "model:cube" and "cube" in slot["name"]
    assert set(slot["gen"]) == {p.name for p in fx.MODEL["params"]}
    send(env, dict(cmd="set", path="clip/0/1/2/gen/speed", value=2.0))
    assert errors(env) == [] and env.comp.slot(0, 1, 2).gen.base("speed") == 2.0
    env.request_path("model:cube")
    env.flush()
    assert not [k for k in env.clip_paths if k.startswith("model:")]


def test_slot_from_model_takes_a_model_id_too(env, models):
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="model:ring_2"))
    assert errors(env) == [] and comp(env)["decks"][0]["slots"]["0:0"]["clip"]["id"] == "model:ring_2"


@pytest.mark.parametrize("bad, why", [("nope", "no model"), ("../x", "model name"), (7, "model name"), (None, "model name"),
                                      ("", "model name")])
def test_slot_from_model_refuses_a_missing_file_or_a_bad_name(env, models, bad, why):
    (i,) = send(env, dict(cmd="slot_from_model", deck=0, layer=1, column=3, model=bad))
    assert errors(env)[-1]["id"] == i and errors(env)[-1]["cmd"] == "slot_from_model"
    assert why in errors(env)[-1]["error"]
    assert "1:3" not in comp(env)["decks"][0]["slots"]


def test_slot_from_model_on_next_fills_an_idle_cell_and_is_refused_on_the_playing_one(env, models):
    from test_stage_engine import playing
    playing(env)
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=5, model="cube", target="next"))
    assert errors(env) == [] and comp(env)["decks"][0]["slots"]["0:5"]["clip"]["id"] == "model:cube"
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="cube", target="next"))   # the playing cell
    assert errors(env)[-1]["cmd"] == "slot_from_model" and "NEXT" in errors(env)[-1]["error"]


def test_randomize_works_on_a_model(env, models):
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="cube"))
    send(env, dict(cmd="slot_randomize_gen", deck=0, layer=0, column=0, seed=3))
    assert errors(env) == []
    g = env.comp.slot(0, 0, 0).gen
    assert any(g.base(p.name) != p.default for p in fx.MODEL["params"])


def test_a_show_with_a_model_saves_and_loads(env, models):
    from test_stage_engine import load
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="cube"))
    send(env, dict(cmd="set", path="clip/0/0/0/gen/hue", value=0.9))
    send(env, dict(cmd="show_save", name="m"))
    env.flush()
    send(env, dict(cmd="show_new"))
    load(env, "m")
    s = env.comp.slot(0, 0, 0)
    assert s.clip_id == "model:cube" and s.gen.base("hue") == pytest.approx(0.9)


def test_a_bad_model_id_in_a_slot_is_refused():
    from stage.model import ClipSlot
    with pytest.raises(ValueError):
        ClipSlot(dict(id="model:Bad Name", name="x", beats=4, frames=1, fps=60))
    assert ClipSlot(dict(id="model:ok", name="x", beats=4, frames=1, fps=60)).gen is not None


def test_gen_name_does_not_take_gen_model():
    assert fx.gen_name("gen:model") is None
    assert fx.gen_name("model:cube") == fx.MODEL_BANK


def test_safety_calls_a_missing_model_file_broken_and_a_present_one_fine(tmp_path):
    from stage.safety import ClipProbe
    (tmp_path / "cube.glb").write_bytes(cube_glb())
    s = ClipProbe(cache=None, path_of=lambda c: None, models_dir=tmp_path)
    assert s.reason("model:cube") is None
    assert "model" in (s.reason("model:gone") or "")


def test_meta_has_the_model_bank():
    m = fx.meta()
    assert m["model"]["prefix"] == "model:" and {p["name"] for p in m["model"]["params"]} >= {"speed", "edges"}
    assert "model" not in m["generators"]


def test_a_preview_only_agent_may_put_a_model_in_an_empty_cell_only():
    from stage import mcp_server as ms
    assert "slot_from_model" in ms._CELL_CMDS and "slot_from_model" in ms._FILL_CMDS


def test_the_assistant_knows_the_command():
    from stage import assistant as a
    assert "slot_from_model" in a.COMMANDS


@pytest.mark.parametrize("ctl", [p.name for p in fx.MODEL["params"]])
def test_the_assistant_and_agents_accept_every_model_control_path(ctl):
    from stage import assistant as a
    ok, why = a.valid_path(f"clip/0/0/0/gen/{ctl}")
    assert ok, why


def test_the_safety_probe_never_stats_a_model_file_on_the_calling_thread_when_in_the_background(tmp_path):
    from stage.safety import ClipProbe
    calls = []
    s = ClipProbe(cache=None, path_of=lambda c: None, models_dir=tmp_path, background=True,
                  exists=lambda p: calls.append(p) or True)
    import threading
    main = threading.current_thread()
    seen = []
    s._exists = lambda p: seen.append(threading.current_thread() is main) or True
    for _ in range(5):
        s.reason("model:cube")
    assert not any(seen)                              # every stat is on the probe's worker, never here


def test_randomize_keeps_a_model_in_the_frame_and_visible(env, models):
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="cube"))
    for seed in range(40):
        send(env, dict(cmd="slot_randomize_gen", deck=0, layer=0, column=0, seed=seed))
        g = env.comp.slot(0, 0, 0).gen
        assert g.base("size") <= 1.3
        assert g.base("fill") + g.base("edges") >= 0.6



# ------------------------------------------------------------------ skins: a library loop wrapped onto a model
@pytest.fixture
def skin_lib(env):
    import stage.library as sl
    from test_stage_engine import make_clip
    cid = make_clip(env.root, "neon-city", beats=8)
    lib = sl.Library(env.root)
    lib.rescan()
    env.library = lib
    yield cid
    lib.close()


def _model_cell(env):
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="cube"))
    assert errors(env) == []


def test_slot_skin_wraps_a_library_loop_onto_a_model_and_keeps_its_path(env, models, skin_lib):
    _model_cell(env)
    send(env, dict(cmd="slot_skin", deck=0, layer=0, column=0, clip_id=skin_lib))
    assert errors(env) == []
    sk = comp(env)["decks"][0]["slots"]["0:0"]["skin"]
    assert sk["id"] == skin_lib and sk["beats"] == 8 and sk["frames"] == 96
    assert skin_lib in env.clip_paths                  # the cache can load it


def test_slot_skin_with_no_clip_takes_the_skin_off(env, models, skin_lib):
    _model_cell(env)
    send(env, dict(cmd="slot_skin", deck=0, layer=0, column=0, clip_id=skin_lib))
    for clear in (None, ""):
        send(env, dict(cmd="slot_skin", deck=0, layer=0, column=0, clip_id=skin_lib))
        send(env, dict(cmd="slot_skin", deck=0, layer=0, column=0, clip_id=clear))
        assert errors(env) == [] and comp(env)["decks"][0]["slots"]["0:0"]["skin"] is None


@pytest.mark.parametrize("bad, why", [("no-such-clip", "library"), ("gen:noise", "library"), ("model:cube", "library"),
                                      ("live:spout:x", "library"), (7, "library")])
def test_slot_skin_refuses_what_is_not_a_library_clip(env, models, skin_lib, bad, why):
    _model_cell(env)
    (i,) = send(env, dict(cmd="slot_skin", deck=0, layer=0, column=0, clip_id=bad))
    assert errors(env)[-1]["id"] == i and errors(env)[-1]["cmd"] == "slot_skin" and why in errors(env)[-1]["error"]
    assert comp(env)["decks"][0]["slots"]["0:0"]["skin"] is None


def test_slot_skin_is_only_for_a_model(env, models, skin_lib):
    send(env, dict(cmd="slot_from_generator", deck=0, layer=0, column=1, generator="noise"))
    send(env, dict(cmd="slot_skin", deck=0, layer=0, column=1, clip_id=skin_lib))
    assert errors(env)[-1]["cmd"] == "slot_skin" and "3D model" in errors(env)[-1]["error"]


def test_a_skin_is_undone_saved_and_loaded(env, models, skin_lib):
    from test_stage_engine import load
    _model_cell(env)
    send(env, dict(cmd="slot_skin", deck=0, layer=0, column=0, clip_id=skin_lib))
    send(env, dict(cmd="undo"))
    assert env.comp.slot(0, 0, 0).skin is None
    send(env, dict(cmd="redo"))
    assert env.comp.slot(0, 0, 0).skin["id"] == skin_lib
    send(env, dict(cmd="show_save", name="skinned"))
    env.flush()
    send(env, dict(cmd="show_new"))
    load(env, "skinned")
    assert env.comp.slot(0, 0, 0).skin["id"] == skin_lib
    assert skin_lib in env._show_clip_ids() if hasattr(env, "_show_clip_ids") else True


def test_the_plan_carries_the_skin_with_a_frame_that_follows_the_beat(env, models, skin_lib):
    _model_cell(env)
    send(env, dict(cmd="slot_skin", deck=0, layer=0, column=0, clip_id=skin_lib))
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=3)
    def skin_of(plan):
        ds = [d for lay in plan["layers"] for d in lay["draws"] if d["clip_id"] == "model:cube"]
        return ds[0].get("skin") if ds else None
    a = skin_of(run(env, 1))
    assert a is not None and a["clip_id"] == skin_lib and 0 <= a["frame"] < 96
    b = skin_of(run(env, 60))                          # one second at 120 bpm: two beats, 24 frames of an 8-beat loop
    assert (b["frame"] - a["frame"]) % 96 == pytest.approx(24, abs=1.5)


def test_the_app_keeps_a_skin_loaded():
    from stage.app import clip_ids
    plan = dict(layers=[dict(draws=[dict(clip_id="model:cube", skin=dict(clip_id="abc", frame=3))])], preview=[])
    assert clip_ids(plan) == {"abc"}


def test_a_shows_skins_are_looked_up_when_it_loads(env, models, skin_lib):
    _model_cell(env)
    send(env, dict(cmd="slot_skin", deck=0, layer=0, column=0, clip_id=skin_lib))
    comp(env)                                          # the structure is published: the engine knows the show's clips
    env.clip_paths.clear()
    env.refresh_paths()
    env.flush()
    assert skin_lib in env.clip_paths


def test_agents_may_skin_a_cell_and_the_assistant_knows_the_command():
    from stage import assistant as a
    from stage import mcp_server as ms
    assert "slot_skin" in ms._CELL_CMDS and "slot_skin" not in ms._FILL_CMDS
    assert "slot_skin" in a.COMMANDS


def test_randomize_on_a_model_never_breaks_it_apart_and_keeps_the_skin_settings(env, models):
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="cube"))
    send(env, dict(cmd="set", path="clip/0/0/0/gen/mapping", value=2))
    send(env, dict(cmd="set", path="clip/0/0/0/gen/skin_scale", value=3.0))
    for seed in range(30):
        send(env, dict(cmd="slot_randomize_gen", deck=0, layer=0, column=0, seed=seed))
        g = env.comp.slot(0, 0, 0).gen
        for calm in ("explode", "shrink", "ripple", "echo", "scan"):
            assert g.base(calm) == 0.0, calm
        assert g.base("copies") == 1 and g.base("glow") <= 0.6
        assert g.base("mapping") == 2 and g.base("skin_scale") == 3.0


def test_a_skin_on_a_playing_model_waits_in_next_until_go(env, models, skin_lib):
    _model_cell(env)
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=2)
    send(env, dict(cmd="slot_skin", deck=0, layer=0, column=0, clip_id=skin_lib, adjust="next"))
    assert errors(env) == []
    assert comp(env)["decks"][0]["slots"]["0:0"].get("skin") is None           # live: no skin yet
    nxt = json.loads(env.structure()[1])["next"]
    assert nxt["slots"][0]["cell"] == [0, 0, 0] and nxt["slots"][0]["slot"]["skin"]["id"] == skin_lib
    send(env, dict(cmd="adjust_commit"))
    assert comp(env)["decks"][0]["slots"]["0:0"]["skin"]["id"] == skin_lib


def test_randomize_leaves_the_fly_through_to_the_operator(env, models):
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="cube"))
    chosen = dict(fly=1, fly_speed=-3.0, axis=2, lane_x=0.4, lane_y=-0.3, look_x=0.2, look_y=-0.1, roll=0.25, fov=0.8,
                  fog=0.7, gap=0.15)
    for k, v in chosen.items():
        send(env, dict(cmd="set", path=f"clip/0/0/0/gen/{k}", value=v))
    for seed in range(20):
        send(env, dict(cmd="slot_randomize_gen", deck=0, layer=0, column=0, seed=seed))
        g = env.comp.slot(0, 0, 0).gen
        for k, v in chosen.items():
            assert g.base(k) == v, (seed, k)
