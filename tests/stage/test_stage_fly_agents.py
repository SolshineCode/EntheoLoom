"""The fly-through's exploring controls and the skin's brightness where agents and logs meet them: the small local
model's context offers them for a model that is flown through (and not the object-mode camera, which does nothing
there), the session log keeps them, and the flight pilot still leaves a flown-through model alone."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import assistant as a  # noqa: E402
from stage import flightpilot as fp  # noqa: E402
import test_stage_assistant_context as tc  # noqa: E402
from test_stage_assistant_context import env  # noqa: E402,F401
import test_stage_obs as to  # noqa: E402

G = "clip/0/1/0/gen/"


def paths(t):
    return {c["path"]: c for c in tc.offered(t) if c.get("cmd") == "set"}


def test_a_flown_through_model_is_offered_its_own_controls_and_every_line_is_valid(env):  # noqa: F811
    tc.fill(env)
    before = paths(tc.text(env))
    assert G + "close" in before and G + "reach" not in before             # object mode: the camera over the model
    env.submit(dict(cmd="set", path=G + "fly", value=1), source="panel")
    tc.run(env, 0.3)
    live = dict(env.live(), health=dict(flying=[dict(clip_id="model:gwaneum", at=0.25)]))   # what the renderer reports while it is flown
    t = tc.ctx.build(env.structure()[1], live, mode="do", target="live")
    assert G + "reach" in paths(tc.ctx.build(env.structure()[1], dict(env.live(), values={G + "fly": 1.0}), mode="do", target="live"))
    for junk in (dict(health="x"), dict(health=dict(flying="x")), dict(values=3), dict(health=dict(flying=[3, None]))):
        tc.ctx.build(env.structure()[1], dict(env.live(), **junk), mode="do", target="live")   # never raises
    p = paths(t)
    for ctl in ("lane_x", "look_x", "reach", "fly_glide", "along", "fly_speed", "skin_gain", "skin_floor"):
        assert G + ctl in p, ctl
        assert a.check_command(p[G + ctl]) == p[G + ctl]
    assert G + "close" not in p and G + "orbit" not in p                   # they do nothing inside a fly-through
    assert "side chamber" in t or "out of the middle" in t                  # said in words a small model can match
    for c in p.values():
        env.submit(dict(c), source="assistant")
    tc.run(env, 0.5)
    assert not env.live()["errors"], env.live()["errors"]


def test_the_session_log_keeps_the_new_controls(tmp_path):
    now = to.T(1000.0)                                                     # the engine with a session log, as test_stage_obs builds it
    an = to.Analyzer()
    (tmp_path / "lib").mkdir()
    eng = to.se.Engine(tmp_path / "lib", tmp_path / "state", analyzer=an, clock=to.Clock(bpm=120.0, now=now), now=now)
    eng.now, eng.an = now, an
    eng.log = to.obs.SessionLog(tmp_path / "state" / "sessions", clock=now, thread=False)
    eng.attach_obs(eng.log)
    try:
        eng.submit(dict(cmd="slot_set", deck=0, layer=1, column=0, clip=tc.clip("cave", model=True)), source="panel")
        to.run(eng, 0.2)
        for ctl, v in (("fly", 1), ("reach", 2.5), ("fly_glide", 0.7), ("along", 0.25), ("skin_gain", 2.0), ("skin_floor", 0.5)):
            eng.submit(dict(cmd="set", path=G + ctl, value=v), source="agent")
        to.run(eng, 0.3)
        rows = [r for r in to.cmds(eng) if r["cmd"].get("cmd") == "set"]
        got = {r["cmd"]["path"]: (r["cmd"]["value"], r["ok"]) for r in rows}
        for ctl, v in (("reach", 2.5), ("fly_glide", 0.7), ("along", 0.25), ("skin_gain", 2.0), ("skin_floor", 0.5)):
            assert got[G + ctl] == (v, True), (ctl, got.get(G + ctl))
    finally:
        eng.close()


def test_the_flight_pilot_does_not_use_the_fly_through_controls():
    assert not set(fp.CONTROLS) & {"fly_glide", "reach", "along", "lane_x", "lane_y", "look_x", "look_y", "skin_gain", "skin_floor"}
