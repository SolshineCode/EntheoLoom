"""The co-pilot's "From: Local model": a small model on this computer picks among the pilot's own ideas."""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import copilot as cp  # noqa: E402
from stage import engine as se  # noqa: E402
from stage import localmodel as lm  # noqa: E402
from stage import obs  # noqa: E402
from stage.clock import Clock  # noqa: E402

FEATURES = ["level", "low", "mid", "high", "flux", "silence", "stale", "kick", "snare", "hat", "onset",
            "kick_n", "snare_n", "hat_n", "onset_n"] + [f"band{i}" for i in range(8)]


class Analyzer:
    def __init__(self):
        self.f = {k: 0.0 for k in FEATURES}

    def features(self):
        return dict(self.f)


class T:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def env(tmp_path):
    now, an = T(), Analyzer()
    (tmp_path / "lib").mkdir()
    eng = se.Engine(tmp_path / "lib", tmp_path / "state", analyzer=an, clock=Clock(bpm=120.0, now=now), now=now)
    eng.now, eng.an = now, an
    eng.log = obs.SessionLog(tmp_path / "state" / "sessions", clock=now, thread=False)
    eng.attach_obs(eng.log)
    yield eng
    eng.close()


def run(eng, seconds, dt=1 / 30):
    for _ in range(max(1, int(round(seconds / dt)))):
        eng.now.t += dt
        eng.an.f["level"] = 0.6
        eng.an.f["kick_n"] = float(math.floor(eng.clock.state().beat))
        eng.frame(dt)


def fill(eng, cols=4, layers=2):
    for l in range(layers):
        for c in range(cols):
            eng.submit(dict(cmd="slot_set", deck=0, layer=l, column=c, clip=dict(id=f"c{l}{c}", name=f"C {l} {c}", beats=4, frames=48, fps=24)), source="panel")
    run(eng, 0.1)


def lines(eng):
    eng.log.flush()
    return [json.loads(ln) for p in sorted(Path(eng.log.folder).glob("session_*.jsonl")) for ln in p.read_text("utf-8").splitlines()]


class Model:
    def __init__(self, pick=1):
        self.pick, self.asked, self.last_error = pick, [], ""

    def choose(self, state, moves, request, plan):
        self.asked.append(list(moves))
        return self.pick


def local(eng, model, have=(lm.DEFAULT_MODEL,), **kw):
    p = lm.LocalPicker(client=lambda name: model, tags=lambda: list(have), logical=lambda: 16, ram=lambda: 16.0,
                       battery=lambda: False, thread=False, **kw)
    eng.attach_local_model(p)
    return p


def test_local_is_a_source_and_off_by_default(env):
    assert "local" in cp.SOURCES and env.copilot.source == "pilot" and env.copilot.look is False
    assert env.live()["copilot"]["local"] == dict(state="off", reason="", model=lm.DEFAULT_MODEL, hint="", latency_s=None, wait_s=0, picks=0)
    assert cp.clean_config(dict(on=True, source="local", look=True)) == dict(on=True, source="local", look=True)
    with pytest.raises(ValueError):
        cp.clean_config(dict(on=True, look="yes"))


def test_the_local_model_picks_among_the_pilots_ideas_which_go_to_preview_only(env):
    fill(env)
    m = Model(pick=1)
    local(env, m)
    env.submit(dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), source="panel")
    env.submit(dict(cmd="copilot", on=True, every_bars=4, source="local", expire_bars=4), source="panel")
    run(env, 3.0)
    assert len(m.asked) == 1 and 2 <= len(m.asked[0]) <= cp.AI_OPTIONS
    p = env.live()["copilot"]["proposal"]
    assert p["made_by"] == "local" and p["state"] == "cued" and p["label"] in m.asked[0][1]
    assert env.live()["copilot"]["local"]["state"] == "ready" and env.live()["copilot"]["local"]["picks"] == 1
    playing = env.live()["transport"]["playing"]
    assert list(playing) == ["0"] and playing["0"]["cell"] == [0, 0]     # the output did not change: it only cued
    rows = lines(env)
    mine = [r for r in rows if r["kind"] == "local"]
    assert len(mine) == 1 and mine[0]["actor"] == dict(kind="copilot", part="local") and mine[0]["what"] == "pick"
    assert mine[0]["model"] == lm.DEFAULT_MODEL and mine[0]["latency_s"] >= 0 and mine[0]["pick"] == 2 and len(mine[0]["options"]) == len(m.asked[0])
    cues = [r for r in rows if r["kind"] == "cmd" and r["actor"]["kind"] == "copilot"]
    assert cues and all(r["cmd"]["cmd"] in lm.CUE_ONLY for r in cues)
    offered = [r for r in rows if r["kind"] == "copilot" and r["what"] == "offered"]
    assert offered[0]["made_by"] == "local"


def test_every_option_the_engine_hands_the_local_model_is_a_cue(env):
    fill(env)
    seen = []
    env.copilot_local = lambda ctx, done: (seen.append(ctx), done(None))
    env.submit(dict(cmd="copilot", on=True, every_bars=4, source="local"), source="panel")
    run(env, 3.0)
    assert seen and seen[0]["ask"] == "pick" and seen[0]["via"] == "local"
    for o in seen[0]["options"]:
        assert o["kinds"] and set(o["kinds"]) <= lm.CUE_ONLY
    assert len(lm.menu(seen[0]["options"])[0]) == len(seen[0]["options"])
    p = env.live()["copilot"]["proposal"]                               # no answer: the pilot's own idea, and it says so
    assert p["made_by"] == "pilot" and "local model" in env.live()["copilot"]["note"]


def test_a_missing_model_falls_back_to_the_pilot_and_the_panel_is_told_what_to_run(env):
    fill(env)
    m = Model()
    local(env, m, have=("other:latest",))
    env.submit(dict(cmd="copilot", on=True, every_bars=4, source="local"), source="panel")
    run(env, 3.0)
    c = env.live()["copilot"]
    assert m.asked == [] and c["proposal"]["made_by"] == "pilot"
    assert c["local"]["state"] == "missing" and c["local"]["hint"] == "run: entheoloom model" and "entheoloom model" in c["note"]


def test_the_governor_is_fed_from_the_frame_rate_and_the_sound_and_the_panel_says_why_it_stands_aside(env):
    fill(env)
    m = Model()
    p = local(env, m, clock=env.now)
    env.submit(dict(cmd="copilot", on=True, every_bars=4, source="local"), source="panel")
    env.target_fps = 60.0                                               # these tests run at 30 frames a second
    run(env, 6.0)                                                       # three bad seconds in a row
    c = env.live()["copilot"]
    assert c["local"]["state"] == "aside" and "frame rate" in c["local"]["reason"] and c["local"]["wait_s"] > 0
    asked, notes, by = len(m.asked), set(), set()
    for _ in range(40):
        run(env, 0.5)
        c = env.live()["copilot"]
        notes.add(c["note"])
        if c["proposal"]:
            by.add((c["proposal"]["id"], c["proposal"]["made_by"]))
    assert len(m.asked) == asked                                        # not asked again while it stands aside
    assert any("standing aside (the frame rate dropped)" in n for n in notes) and "pilot" in {b for _, b in by}
    told = [r for r in lines(env) if r["kind"] == "local" and r["what"] == "aside"]
    assert len(told) == 1 and "frame rate" in told[0]["why"]            # said once for one stall, not at every question
    assert p.gov.target_fps == 60.0


def test_no_local_model_attached_is_the_pilots_idea(env):
    fill(env)
    env.submit(dict(cmd="copilot", on=True, every_bars=4, source="local"), source="panel")
    run(env, 3.0)
    assert env.live()["copilot"]["proposal"]["made_by"] == "pilot"


def test_a_still_for_the_local_model_is_the_output_and_never_while_a_camera_is_open(env):
    pytest.importorskip("PIL")
    import io

    import numpy as np
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.full((8, 8, 3), 200, np.uint8)).save(buf, "JPEG")
    env.monitor_jpeg_at = lambda name: (buf.getvalue(), 0.1) if name == "output" else None
    jpeg = env._local_still()                                           # the JPEG alone: it is decoded on the model's thread
    assert jpeg == buf.getvalue() and lm.exposure(lm.decode_rgb(jpeg)) == "too_bright"
    env.live_source_ids_fn = lambda: ["live:cam:0"]
    assert env._local_still() is None
    env.live_source_ids_fn = lambda: ["live:spout:x"]
    assert env._local_still() is not None
    env.monitor_jpeg_at = lambda name: (buf.getvalue(), 9.0)            # an old picture (a camera may have been on it): no
    assert env._local_still() is None


# ================================================================== after the second review (2026-12-14)

def feed(eng, fps, seconds):
    """`seconds` of show at `fps` frames a second."""
    for _ in range(int(seconds * fps)):
        eng.now.t += 1 / fps
        eng.an.f["level"] = 0.6
        eng.frame(1 / fps)


def test_one_fast_moment_does_not_make_the_model_stand_aside_for_good(env):
    fill(env)
    p = local(env, Model(), clock=env.now)
    env.submit(dict(cmd="copilot", on=True, every_bars=4, source="local"), source="panel")
    assert env.target_fps is None                                       # no known target: the run's own usual rate is the measure
    feed(env, 60.0, 20)
    feed(env, 240.0, 1.2)                                               # a spike (a window was hidden for a moment)
    feed(env, 60.0, 40)
    assert p.gov.wait_left(env.now()) == 0.0 and env.live()["copilot"]["local"]["state"] != "aside"
    assert abs(p.gov.target_fps - 60.0) < 1.0
    feed(env, 30.0, 6)                                                  # a real drop is still seen
    assert env.live()["copilot"]["local"]["state"] == "aside"
    feed(env, 30.0, 200)                                                # ... and a show that settles at 30 is, in time, a show at 30
    assert abs(p.gov.target_fps - 30.0) < 1.0


def test_the_show_is_watched_whenever_a_local_model_is_attached(env):
    fill(env)
    p = local(env, Model(), clock=env.now)
    env.target_fps = 60.0
    run(env, 6.0)                                                       # the co-pilot is off; the Assistant may be using the model
    assert p.gov.wait_left(env.now()) > 0.0 and "standing aside" in p.aside() and "frame rate" in p.aside()
    assert env.live()["copilot"]["local"]["state"] == "off"            # the co-pilot's own line still says it is off


def test_the_picture_is_asked_for_ahead_and_a_camera_closed_just_now_still_counts(env):
    pytest.importorskip("PIL")
    import io

    import numpy as np
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.full((8, 8, 3), 200, np.uint8)).save(buf, "JPEG")
    asked = []
    env.monitor_jpeg_at = lambda name: (asked.append((name, env.now())), (buf.getvalue(), 0.1))[1]
    fill(env)
    local(env, Model(), clock=env.now)
    env.submit(dict(cmd="copilot", on=True, every_bars=4, source="local"), source="panel")
    run(env, 3.0)
    assert asked == []                                                  # looking is off: no picture is made for the model
    env.submit(dict(cmd="copilot", on=True, every_bars=4, source="local", look=True), source="panel")
    run(env, 3.0)
    assert len(asked) >= 2 and {n for n, _ in asked} == {"output"}      # the monitor is kept making them, so one is there at the question
    assert env._local_still() == buf.getvalue()                         # the JPEG alone: it is decoded on the model's thread
    env.live_source_ids_fn = lambda: ["live:cam:0"]
    run(env, 0.2)
    assert env._local_still() is None
    env.live_source_ids_fn = lambda: []
    run(env, 1.0)
    assert env._local_still() is None                                   # closed a second ago: a picture in the pipe may still show it
    run(env, 2.5)
    assert env._local_still() == buf.getvalue()
    n = len(asked)
    env.live_source_ids_fn = lambda: ["live:cam:0"]
    run(env, 3.0)
    assert len(asked) == n                                              # and none is asked for while a camera is open
