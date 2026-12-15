"""The theme show in the engine: the `theme` command, the live packet, the Full show playing a storyboard."""
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_stage_anchor_agent import write_model  # noqa: E402
from test_stage_anchor_find import head  # noqa: E402
from test_stage_engine import env, errors, run  # noqa: E402,F401  (env is a fixture)
from test_stage_showpilot import make_clip  # noqa: E402

from stage import engine as se  # noqa: E402
from stage import library as sl  # noqa: E402

SIDECARS = dict(gibbon_skull=dict(title="Gibbon skull", license="CC0", source="Smithsonian Open Access", tags=["ape"]),
                orangutan_skull=dict(title="Orangutan skull", license="CC0", source="Smithsonian Open Access", tags=["ape"]),
                lincoln=dict(title="Abraham Lincoln life mask", license="CC0", tags=["face", "human"]),
                hayes=dict(title="Rutherford B. Hayes bust", license="CC BY-NC 4.0", tags=["human"]))


@pytest.fixture
def world(env):
    d = env.root / "models"
    t = head(20)
    for name, side in SIDECARS.items():
        write_model(d, name, t)
        (d / f"{name}.json").write_text(json.dumps(side), encoding="utf-8")
    write_model(d, "lattice", t)                                     # a model with no sidecar
    (d / "broken.json").write_text("{not json", encoding="utf-8")
    env.ids = dict(bones=make_clip(env.root, "bone-field", ["bones", "fossil"]), cave=make_clip(env.root, "cave-wall", ["cave", "fire"]),
                   sea=make_clip(env.root, "deep-blue", ["ocean", "waves"]))
    lib = sl.Library(env.root)
    lib.rescan()
    env.library = lib
    yield env
    lib.close()


def settle(env, s=30.0):
    t0 = time.monotonic()
    while True:
        run(env, 1)
        env.flush(5.0)
        if not env.theme_desk.busy:
            break
        assert time.monotonic() - t0 < s
        time.sleep(0.01)
    env.now.advance(0.3)
    run(env, 2)


def theme(env, source="panel", **c):
    env.submit(dict(cmd="theme", **c), source=source)
    settle(env)
    return env.live()["theme"]


def slots(env):
    env.now.advance(0.2)
    run(env, 1)
    return json.loads(env.structure()[1])["comp"]["decks"][0]["slots"]


def test_the_live_packet_has_the_theme_and_the_command_is_registered(world):
    env = world
    assert env.live()["theme"] == dict(busy=False, error=None, plan=None, run=None, notes=[], model=False, rev=0)
    assert "theme" in se._ENGINE_CMDS and "theme" in se.PILOT_NOT_OPERATOR


def test_a_theme_is_planned_from_the_library_and_the_models_with_their_sidecars(world):
    env = world
    edit = env._edit
    th = theme(env, op="plan", theme="Human Evolution", chapters=4)
    assert errors(env) == [] and th["error"] is None and th["plan"]["planner"] == "rules"
    fronts = [next(i for i in ch["items"] if i["kind"] == "model") for ch in th["plan"]["chapters"]]
    assert [f["id"] for f in fronts][2:] == ["model:lincoln", "model:hayes"]
    assert {f["id"] for f in fronts[:2]} == {"model:gibbon_skull", "model:orangutan_skull"}
    assert fronts[2]["title"] == "Abraham Lincoln life mask"            # (the sidecar's title)
    used = {i["id"] for ch in th["plan"]["chapters"] for i in ch["items"]}
    assert env.ids["sea"] not in used and "model:lattice" not in used and env.ids["bones"] in used
    assert env._edit == edit and slots(env) == {}                       # planning changes nothing in the show
    assert env.showpilot.on is False


def test_start_builds_the_grid_and_the_full_show_plays_the_chapters_in_order_as_3d_morphs(world):
    env = world
    theme(env, op="plan", theme="Human Evolution", chapters=4, chapter_bars=8)
    th = theme(env, op="start")
    assert errors(env) == [] and th["run"]["columns"] == [0, 1, 2, 3] and env.showpilot.on is True
    got = slots(env)
    assert {k: v["clip"]["id"] for k, v in got.items() if k.startswith("1:")} == {
        "1:2": "model:lincoln", "1:3": "model:hayes", **{k: got[k]["clip"]["id"] for k in ("1:0", "1:1")}}
    assert got["0:0"]["clip"]["id"] == env.ids["bones"] and env.ids["bones"] in env.clip_paths
    seen, kinds = [], []
    real_go = env.transport.go

    def spy(unit=None, transition=None, *a, **k):
        kinds.append((transition or {}).get("kind"))
        return real_go(unit, transition, *a, **k)
    env.transport.go = spy
    for _ in range(36 * 4):                                             # 36 bars at 120 bpm, in half-second steps
        run(env, 30)
        col = {tuple(v["cell"])[1] for v in env.live()["transport"]["playing"].values() if v.get("cell")}
        if col and (not seen or seen[-1] != col):
            seen.append(col)
    assert seen == [{0}, {1}, {2}, {3}], seen
    assert errors(env) == [] and env.live()["showpilot"]["paused_by_operator"] is False
    assert len(kinds) == 3 and all(k.endswith("3d") for k in kinds), kinds              # model follows model: a 3D morph (the first came before the spy)
    run_ = env.live()["theme"]["run"]
    assert run_["chapter"] == 3 and run_["done"] is True and "Theme:" in env.live()["showpilot"]["reason"]
    assert env.live()["flight"]["holding"] == []                        # the 32-bar hold of a new model gives way to the story


def test_start_leaves_the_operator_s_own_cells_alone(world):
    env = world
    env.submit(dict(cmd="slot_from_model", deck=0, layer=1, column=0, model="lattice"))
    run(env, 2)
    theme(env, op="plan", theme="Human Evolution", chapters=3)
    th = theme(env, op="start")
    assert th["run"]["columns"] == [1, 2, 3] and slots(env)["1:0"]["clip"]["id"] == "model:lattice"


def test_stop_takes_the_theme_away_and_leaves_the_full_show_and_the_grid(world):
    env = world
    theme(env, op="plan", theme="Human Evolution", chapters=3)
    theme(env, op="start")
    run(env, 200)
    assert env.showpilot.theme is not None
    th = theme(env, op="stop")
    assert th["run"] is None and th["plan"] is not None and env.showpilot.theme is None and env.showpilot.on is True and len(slots(env)) >= 3


def test_skip_and_hold_reach_the_run_and_bad_commands_are_errors(world):
    env = world
    theme(env, op="plan", theme="Human Evolution", chapters=3)
    theme(env, op="start")
    run(env, 30)
    assert theme(env, op="skip")["run"]["chapter"] == 1
    assert theme(env, op="hold", on=True)["run"]["hold"] is True
    n = len(errors(env))
    theme(env, op="reorder", order=[5])
    theme(env, op="nope")
    assert len(errors(env)) == n + 2 and "theme" in str(errors(env)[-1])


def test_a_show_load_ends_the_run(world):
    env = world
    theme(env, op="plan", theme="Human Evolution", chapters=3)
    theme(env, op="start")
    run(env, 30)
    env.submit(dict(cmd="show_new"))
    run(env, 3)
    assert env.live()["theme"]["run"] is None and env.showpilot.theme is None and env.live()["theme"]["plan"] is not None


def test_record_asks_the_recorder_for_a_fixed_length_with_credits_and_says_when_there_is_none(world):
    env = world
    theme(env, op="plan", theme="Human Evolution", chapters=4)
    n = len(errors(env))
    theme(env, op="record", seconds=64)
    assert len(errors(env)) == n + 1 and "recording is not available" in str(errors(env)[-1]) and env.live()["theme"]["run"] is None
    got = []
    env.recorder_command = got.append
    th = theme(env, op="record", seconds=64, music="Test tone, CC0")
    assert len(got) == 1 and got[0]["op"] == "start" and got[0]["seconds"] == 64
    text = "\n".join(got[0]["credits"])
    assert 'Theme: "Human Evolution"' in text and "Rutherford B. Hayes bust. CC BY-NC 4.0, non-commercial use only" in text
    assert "Parts of this are licensed for non-commercial use only: so is this video." in text and "Music: Test tone, CC0" in text
    assert th["run"]["recording"] is True and th["run"]["bars"] == [8, 8, 8, 8] and env.showpilot.on is True


def test_record_is_refused_while_a_recording_runs_or_the_disk_is_low(world):
    env = world
    theme(env, op="plan", theme="Human Evolution", chapters=4)
    got = []
    env.recorder_command = got.append
    for why in ("a recording is already running: stop it first", "less than 500 MB free on the recordings drive"):
        env.recorder_ready = lambda: why
        n = len(errors(env))
        th = theme(env, op="record", seconds=64)
        assert len(errors(env)) == n + 1 and why in str(errors(env)[-1]) and th["run"] is None and got == []
    env.recorder_ready = lambda: ""
    assert theme(env, op="record", seconds=64)["run"]["recording"] is True and len(got) == 1


def test_start_faces_anchored_models_to_the_camera_and_keeps_the_camera_near_their_front(world):
    env = world
    from stage import anchors as an
    from stage import themedesk as td
    side = [[0.5, 0.3, 0.2], [0.5, 0.3, -0.2], [0.5, 0.0, 0.0]]            # looks along +x: a quarter turn from the camera
    an.save(env.root / "models", "lincoln", dict(eye_l=side[0], eye_r=side[1], mouth=side[2]))
    theme(env, op="plan", theme="Human Evolution", chapters=4, chapter_bars=8)
    assert env.flight.orbit_reach == 1.0
    th = theme(env, op="start")
    assert errors(env) == [] and any("3 of the 3D models have no anchors" in n for n in th["notes"])
    slots(env)
    gen = lambda col, name: env.comp.decks[0].slots[(1, col)].gen.base(name)
    want = an.facing(side, offset=td.FACE_OFFSETS[2])
    assert (gen(2, "speed"), gen(2, "turn"), gen(2, "tilt"), gen(2, "roll")) == (0.0, round(want["turn"], 4), round(want["tilt"], 4), round(want["roll"], 4))
    assert abs(abs(gen(2, "turn")) - 0.5) < 0.2 and gen(3, "speed") == 0.25 and gen(3, "turn") == 0.0       # hayes has no anchors: as it was
    assert env.flight.orbit_reach == se.THEME_ORBIT_REACH <= 0.25
    theme(env, op="stop")
    run(env, 3)
    assert env.flight.orbit_reach == 1.0


def test_a_sender_stage_does_not_know_is_logged_as_http_not_as_the_panel(world):
    env = world
    lines = []

    class Log:
        enabled = True

        def emit(self, kind, who=None, **f):
            lines.append((kind, f))
    env.obs = Log()
    env.submit(dict(cmd="theme", op="plan", theme="Human Evolution", chapters=3), source=None, who=dict(via="http"))
    settle(env)
    planned = [f for k, f in lines if k == "theme" and f.get("what") == "planned"]
    assert planned and planned[-1]["by"] == "http"
    env.submit(dict(cmd="theme", op="plan", theme="Human Evolution", chapters=3))
    settle(env)
    assert [f for k, f in lines if k == "theme" and f.get("what") == "planned"][-1]["by"] == "unknown"


def test_the_session_log_says_what_the_theme_show_did(world):
    env = world
    lines = []

    class Log:
        pos = hush = None

        def emit(self, kind, who=None, **f):
            lines.append((kind, who, f))
            return True

        def __getattr__(self, name):
            return lambda *a, **k: None
    env.obs = Log()
    theme(env, op="plan", theme="Human Evolution", chapters=3, chapter_bars=8)
    theme(env, op="start")
    run(env, 60 * 18)
    mine = [(w, f["what"]) for k, w, f in lines if k == "theme"]
    assert [m[1] for m in mine][:4] == ["planned", "started", "chapter", "chapter"]
    assert all(w == dict(kind="showpilot", part="theme") for w, _ in mine)


def test_the_local_model_plans_only_by_picking_from_lists(world):
    env = world
    asked = []

    def pick(question, options):
        asked.append((question, list(options)))
        if "fits the theme" in question:
            return options.index("ocean") if "ocean" in options else len(options) - 1
        return 0
    env.theme_desk.chooser = pick
    env.theme_desk._spawn = lambda fn: fn()
    th = theme(env, op="plan", theme="The long voyage", chapters=3, planner="model")
    assert th["plan"]["planner"] == "model" and th["model"] is True and asked
    assert th["plan"]["notes"][0] == "words added by the model: ocean"
    assert env.ids["sea"] in {i["id"] for ch in th["plan"]["chapters"] for i in ch["items"] if not i.get("filler")}
    assert all(isinstance(o, str) for _, opts in asked for o in opts)
