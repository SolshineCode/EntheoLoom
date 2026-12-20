"""The demo pilot and long clips: it is an automatic driver, so a protected clip plays to its end before the pilot may
replace it (LONG_CLIPS_DESIGN.md, "Play-to-end protection"). It composes around a protected layer that plays a clip
once, may still pick a natural loop's layer (the engine holds that launch for the loop's seam), never dims a
protected layer, and its commands reach Stage marked automatic (source "demopilot": over HTTP with
`X-Stage-Client: demo-pilot`, offline directly). It is not an AI agent to the flash limiter: that stays opt-in."""
import io
import json
import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from stage import demo_pilot as dp  # noqa: E402
from stage import engine as se  # noqa: E402
from stage import offline as off  # noqa: E402
from stage.audio import FEATURE_KEYS  # noqa: E402
from stage.clock import Clock  # noqa: E402

REQ = ["film", "cube-a-4b", "cube-b-4b"]
EXTRA = ["deer-4b", "city-4b", "lotus-4b"]


class LongStage:
    """A fake Stage whose layer 0 plays a protected clip: `left_s` seconds to go, played `play` (once_hold, loop)."""

    def __init__(self, play="once_hold", left_s=10.0):
        self.posted, self.fps = [], 60.0
        self.playing = {"0": {"cell": [0, 0], "long": True, "protected": True, "play": play, "left_s": left_s}}
        self.hold = True                      # launches on a protected layer wait (as the engine does for "agent")

    def post(self, cmds):
        self.posted.append(list(cmds))
        for c in cmds:
            if c.get("cmd") == "launch_cell":
                cur = self.playing.get(str(c["layer"])) or {}
                if self.hold and cur.get("protected") and (cur.get("left_s") or 0) > 0:
                    continue
                self.playing[str(c["layer"])] = {"cell": [0, c["column"]]}
        return True

    def live(self):
        return {"fps": self.fps, "transport": {"playing": json.loads(json.dumps(self.playing))}}

    def end_film(self):
        self.playing["0"]["left_s"] = 0.0


def make(stage, model="1", required=REQ, extras=EXTRA, **kw):
    lines = []
    p = dp.Pilot(required=required, extras=extras, ask=lambda prompt, strict=False: model, post=stage.post,
                 live=stage.live, layers=2, rng=random.Random(5), log=lines.append, sleep=lambda s: None, settle=0.0,
                 constrained=False, **kw)
    p.scene[0] = "film"                       # the film opened the show on layer 0
    p.played.append("film")
    return p, lines


def launches(stage, layer=None):
    return [c for cmds in stage.posted for c in cmds if c.get("cmd") == "launch_cell"
            and (layer is None or c["layer"] == layer)]


# ---------------------------------------------------------------- reading Stage
def test_protected_layers_are_read_from_live_once_clips_with_time_left_only():
    s = LongStage()
    s.playing["1"] = {"cell": [0, 2], "long": True, "protected": True, "play": "loop", "left_s": 3.0}
    p, _ = make(s)
    assert p.protected() == {0: dict(play="once_hold", left_s=10.0), 1: dict(play="loop", left_s=3.0)}
    s.end_film()
    assert set(p.protected()) == {1}          # a once clip that has ended is free


def test_no_live_means_nothing_is_protected():
    p = dp.Pilot(required=["a"], extras=[], ask=lambda *a, **k: "1", post=lambda c: True, live=None, layers=1)
    assert p.protected() == {}


def test_blocked_layers_are_once_clips_not_natural_loops():
    s = LongStage(play="loop")
    p, _ = make(s)
    assert p.blocked_layers() == set()        # a natural loop: the engine waits for its seam, the pilot may pick it
    s2 = LongStage(play="once_next")
    p2, _ = make(s2)
    assert p2.blocked_layers() == {0}


# ---------------------------------------------------------------- composing around a protected clip
def test_the_pilot_never_launches_on_a_layer_whose_protected_clip_has_not_ended():
    s = LongStage(play="once_hold", left_s=30.0)
    p, lines = make(s, model="1")
    recs = [p.tick(i + 1, ticks_left=10) for i in range(6)]
    assert s.playing["0"]["cell"] == [0, 0]   # the film was never cut
    assert launches(s, layer=1)               # it went on composing on the other layer
    on_zero = {c for c, (layer, _) in p.slot.items() if layer == 0}
    assert all(not (set(r["menu"]) & on_zero) for r in recs if not r["forced"])
    for r in recs:                            # only a forced required clip goes there, and it waits for the end
        if r.get("choice") in on_zero:
            assert r["forced"] and r["held"]["layer"] == 0
    assert all(c for c in launches(s, layer=0)) and len(launches(s, layer=0)) <= 1


def test_once_the_protected_clip_ends_its_layer_is_offered_again():
    s = LongStage(play="once_hold", left_s=30.0)
    p, lines = make(s, model="1")
    p.tick(1, ticks_left=10)
    s.end_film()
    on_zero = {c for c, (layer, _) in p.slot.items() if layer == 0 and c != "film"}
    seen = set()
    for i in range(8):
        rec = p.tick(i + 2, ticks_left=10)
        seen |= set(rec["menu"])
    assert seen & on_zero


def test_a_forced_required_clip_on_a_protected_layer_is_queued_for_the_end_not_cut_in():
    s = LongStage(play="once_hold", left_s=30.0)
    p, lines = make(s, model="do nothing", required=["film", "cube-a-4b"], extras=["deer-4b"])
    layer, col = p.slot["cube-a-4b"]
    assert layer == 1                         # make it land on the film's layer instead:
    p.slot["cube-a-4b"], p.slot["deer-4b"] = (0, col), (1, col)
    rec = p.tick(1, ticks_left=0)             # forced: nothing else may cover it in time
    assert rec["forced"] and rec["held"] == dict(layer=0, left_s=30.0)
    assert rec["confirmed"] is None and "cube-a-4b" not in p.played and p.misses == 0
    assert p.pending == {0: "cube-a-4b"}
    s.end_film()                              # the engine fires the waiting launch on the film's last frame
    s.playing["0"] = {"cell": [0, col]}
    p.tick(2, ticks_left=5)
    assert "cube-a-4b" in p.played and p.scene[0] == "cube-a-4b" and p.pending == {}


def test_a_natural_loop_layer_can_be_picked_and_waits_for_the_seam_in_the_engine():
    s = LongStage(play="loop", left_s=2.0)
    p, lines = make(s, model="1")
    offered = set()
    for i in range(8):
        offered |= set(p.tick(i + 1, ticks_left=10)["menu"])
    on_zero = {c for c, (layer, _) in p.slot.items() if layer == 0 and c != "film"}
    assert offered & on_zero


def test_focus_leaves_a_protected_layer_alone():
    cmds = dp.focus_cmds(layer=1, layers=3, hero=True, opacity=0.25, keep={0})
    assert {c["path"] for c in cmds} == {"layer/1/opacity", "layer/2/opacity"}
    assert {c["path"]: c["value"] for c in cmds}["layer/2/opacity"] == 0.25


def test_a_hero_pick_does_not_dim_the_protected_film():
    s = LongStage(play="once_hold", left_s=30.0)
    p, lines = make(s, model="1")
    for i in range(4):
        p.tick(i + 1, ticks_left=10)
    sets = [c for cmds in s.posted for c in cmds if c.get("cmd") == "set"]
    assert sets and all(c["path"] != "layer/0/opacity" for c in sets)


# ---------------------------------------------------------------- marked automatic on the way in
def test_the_http_client_marks_its_commands_as_the_demo_pilots(monkeypatch):
    seen = {}

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_open(req, timeout=None):
        seen.update({k.lower(): v for k, v in req.header_items()})
        return Resp(b'{"ok": true, "ids": [1]}')

    monkeypatch.setattr(dp._DIRECT, "open", fake_open)
    assert dp.StageClient("http://127.0.0.1:1", "tok").post([dict(cmd="launch_cell", deck=0, layer=0, column=0)])
    assert seen.get("x-stage-client") == "demo-pilot"
    assert "x-agent" not in seen                  # not an AI agent: that would force the flash limiter on


def test_the_server_maps_the_demo_pilot_header_to_its_source():
    from stage import server as ss

    class H:
        headers = {"X-Stage-Client": "demo-pilot"}
    assert ss.StageServer.sender(H())[0] == "demopilot"


class FakeNow:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeAnalyzer:
    def features(self):
        return {k: 0.0 for k in FEATURE_KEYS}


@pytest.fixture
def eng(tmp_path):
    now = FakeNow()
    root = tmp_path / "lib"
    root.mkdir()
    e = se.Engine(root, tmp_path / "state", analyzer=FakeAnalyzer(), clock=Clock(bpm=120.0, now=now), now=now)
    e.now = now
    yield e
    e.close()


def _run(e, seconds, dt=1 / 30):
    for _ in range(int(round(seconds / dt))):
        e.now.t += dt
        e.frame(dt)


def _cell(e, layer):
    p = e.transport.state()["playing"].get(str(layer))
    return tuple(p["cell"]) if p and p.get("cell") else None


def test_the_offline_pilot_launch_waits_for_a_protected_clips_end_in_the_real_engine(eng):
    film = dict(id="film", name="Film", beats=8, frames=120, fps=30.0, kind="long", play="once_hold", protect=True)
    eng.submit(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=film))
    eng.submit(dict(cmd="slot_set", deck=0, layer=0, column=1, clip=dict(id="c1", name="L", beats=4, frames=48, fps=24)))
    _run(eng, 0.1)
    eng.submit(dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), source="panel")
    _run(eng, 0.5)
    assert _cell(eng, 0) == (0, 0)
    off.engine_post(eng)([dict(cmd="launch_cell", deck=0, layer=0, column=1, unit="now")])
    _run(eng, 2.0)                            # 8 beats at 120 bpm is 4 s: the film has not ended
    assert _cell(eng, 0) == (0, 0)
    _run(eng, 2.0)
    assert _cell(eng, 0) == (0, 1)            # it ended, then the pilot's launch fired


def test_engine_post_submits_as_an_automatic_source():
    got = []

    class E:
        def submit(self, c, source=None, who=None):
            got.append((source, who))
    off.engine_post(E())([dict(cmd="set", path="x", value=1)])
    assert got[0][0] == "demopilot" and got[0][0] in se.AUTO_SOURCES
    assert got[0][0] not in se.AGENT_SOURCES
    assert got[0][1].get("via") == "offline"


def test_the_demo_pilots_commands_never_force_the_flash_limiter(eng):
    eng.submit(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=dict(id="c1", name="L", beats=4, frames=48, fps=24)))
    off.engine_post(eng)([dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now")])
    _run(eng, 0.5)
    st = eng.flash_limit_state()
    assert st["on"] is False and st["by"] is None
