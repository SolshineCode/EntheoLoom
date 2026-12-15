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


# ------------------------------------------------------------------ a calibrated object: `projector`, `objcal`, the pose on the draw

def calibrate(env, model="model:cube"):
    """A whole hand calibration through the engine's commands: the cube's corners at the synthetic projector."""
    import numpy as np
    from test_stage_pose import project, projector
    p, _, _ = projector()
    c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) / np.sqrt(3.0)
    pts = np.delete(c, int(np.argmin(c @ [0.62, 0.48, 0.66])), axis=0)
    send(env, dict(cmd="objcal", op="begin", model=model))
    for i, (q, u) in enumerate(zip(pts, project(p, pts))):
        send(env, dict(cmd="objcal", op="point_add", p=[float(v) for v in q], x=float(u[0]), y=float(u[1])))
    send(env, dict(cmd="objcal", op="accept"))               # the solve is the worker's: accept finishes when it is back
    for _ in range(3):
        if env.mapping.objcal.session is None:
            break
        env.flush()
        run(env)
    assert env.mapping.objcal.session is None
    return p


def model_draws(plan, cid="model:cube"):
    return [d for lay in plan["layers"] for d in lay["draws"] if d["clip_id"] == cid]


def test_projector_is_the_last_control_of_the_model_bank_and_off_by_default():
    last = {p.name: p for p in fx.MODEL["params"]}["projector"]      # (the fly-through and skin controls were appended after it)
    assert last.name == "projector" and last.kind == "bool" and last.default == 0 and (last.lo, last.hi) == (0, 1)
    assert [p.name for p in fx.MODEL["params"]][[p.name for p in fx.MODEL["params"]].index("projector") - 1] == "orbit"   # append-only: everything before keeps its place (the fly-through and skin controls came after)


def test_a_show_saved_before_the_control_existed_still_loads(env, models):
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="cube"))
    d = env.comp.state()
    slot = d["decks"][0]["slots"]["0:0"]
    assert "projector" in slot["gen"]
    del slot["gen"]["projector"]                                          # as an older show file has it
    from stage import model as sm
    again = sm.Composition.from_json(json.loads(json.dumps(d)))
    assert again.slot(0, 0, 0).gen.base("projector") == 0 and again.slot(0, 0, 0).gen.base("orbit") == 0.0


def test_objcal_is_an_engine_command_and_its_refusals_are_errors(env, models):
    env.mapping.attach_output(None, (1280, 800))
    (i,) = send(env, dict(cmd="objcal", op="point_add", p=[0, 0, 0]))
    assert errors(env)[-1] == dict(id=i, cmd="objcal", error="no calibration is running: begin one first")
    send(env, dict(cmd="objcal", op="begin", model="cube"))
    assert errors(env)[-1]["cmd"] == "objcal" and "model:box" in errors(env)[-1]["error"]
    n = len(errors(env))
    send(env, dict(cmd="objcal", op="begin", model="model:cube"))
    assert len(errors(env)) == n and env.live()["mapping"]["objects"]["session"]["model"] == "model:cube"
    assert env.structure()[0] == env.structure()[0] and "objcal" not in json.dumps(env.comp.state())
    send(env, dict(cmd="objcal", op="cancel"))
    assert env.live()["mapping"]["objects"] == dict(session=None, poses=[])
    calibrate(env)
    assert len(errors(env)) == n
    live = env.live()["mapping"]["objects"]
    assert [x["model"] for x in live["poses"]] == ["model:cube"] and live["poses"][0]["fit"] == "lens"
    run(env, 10)                                                          # (the editor's JSON goes out ten times a second)
    full = json.loads(env.mapping_api()[1])                                # GET /api/mapping carries the points
    assert len(full["outputs"][0]["objects"]["model:cube"]["points"]) == 7 and full["outputs"][0]["lens"]["f"] > 0
    assert full["objcal"] is None


def test_a_playing_model_with_projector_on_and_a_saved_pose_carries_the_pose(env, models):
    env.mapping.attach_output(None, (1280, 800))
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="cube"))
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=3)
    (d,) = model_draws(run(env))
    assert "pose" not in d and d["gen"]["projector"] == 0
    send(env, dict(cmd="set", path="clip/0/0/0/gen/projector", value=1, adjust="live"))
    (d,) = model_draws(run(env))
    assert "pose" not in d                                                # on, but nothing calibrated: drawn as usual
    p = calibrate(env)
    (d,) = model_draws(run(env))
    assert set(d["pose"]) == {"p", "size", "rev"} and d["pose"]["size"] == [1280, 800]
    import numpy as np
    from test_stage_pose import holdout, project
    assert np.abs(project(d["pose"]["p"], holdout()) - project(p, holdout())).max() < 0.05
    from stage.render import models as M
    assert M.pose_parse(d["pose"]) is not None
    send(env, dict(cmd="set", path="clip/0/0/0/gen/projector", value=0, adjust="live"))
    assert "pose" not in model_draws(run(env))[0]
    send(env, dict(cmd="set", path="clip/0/0/0/gen/projector", value=1, adjust="live"))
    send(env, dict(cmd="objcal", op="remove", model="model:cube"))
    assert "pose" not in model_draws(run(env))[0] and errors(env) == []
    send(env, dict(cmd="surf", op="undo"))                                # the Mapping view's undo brings the pose back
    assert "pose" in model_draws(run(env))[0]


def test_another_model_does_not_get_this_models_pose(env, models):
    env.mapping.attach_output(None, (1280, 800))
    calibrate(env, "model:cube")
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="ring_2"))
    send(env, dict(cmd="set", path="clip/0/0/0/gen/projector", value=1))
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), frames=3)
    (d,) = model_draws(run(env), "model:ring_2")
    assert "pose" not in d


def test_randomize_leaves_projector_alone(env, models):
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="cube"))
    for want in (1, 0):
        send(env, dict(cmd="set", path="clip/0/0/0/gen/projector", value=want))
        for seed in range(12):
            send(env, dict(cmd="slot_randomize_gen", deck=0, layer=0, column=0, seed=seed))
            assert env.comp.slot(0, 0, 0).gen.base("projector") == want


def test_blackout_darkens_the_crosshair_aid_too(env, models):
    assert env.mapping.dark is False
    send(env, dict(cmd="blackout", op="toggle"))
    assert env.live()["safety"]["blackout"] is True and env.mapping.dark is True
    send(env, dict(cmd="blackout", op="toggle"))
    assert env.mapping.dark is False


def test_a_vertex_number_needs_the_models_points_and_gets_them(env, models):
    env.mapping.attach_output(None, (1280, 800))
    send(env, dict(cmd="objcal", op="begin", model="model:cube"))
    send(env, dict(cmd="objcal", op="point_add", vertex=0))
    assert "not loaded" in errors(env)[-1]["error"]                       # asked before anybody read the model
    env.flush()                                                           # (that refusal started the read on the worker)
    n = len(errors(env))
    send(env, dict(cmd="objcal", op="point_add", vertex=0))
    assert len(errors(env)) == n
    pts = env.model_points("model:cube")
    assert pts["landmarks"] == 8 and len(pts["points"]) == 8
    assert env.mapping.objcal.session.points[0][:3] == pts["points"][0]
    send(env, dict(cmd="objcal", op="point_add", vertex=99))
    assert "vertex" in errors(env)[-1]["error"]
    assert env.model_points("model:nope") is None and env.model_points("../cube") is None
