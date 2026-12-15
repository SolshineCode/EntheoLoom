"""stage.flightpilot: the Full show flies playing 3D models with slow camera moves. No GL, no sound."""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import engine as se  # noqa: E402
from stage import flightpilot as fp  # noqa: E402
from stage import obs  # noqa: E402
from stage import showpilot as sp  # noqa: E402
from stage.clock import Clock  # noqa: E402

HOME = dict(close=0.0, aim_x=0.0, aim_y=0.0, orbit=0.0, graze=0.0, glide=0.4, fly=0)


class World:
    """A stand-in for the engine: model clips with their values; the pilot's `set` commands are applied one beat later."""

    def __init__(self, n=1, **values):
        self.models = [dict(key=100 + i, path=f"clip/0/{i}/0/gen", name=f"model:m{i}", layer=i, playing=True,
                            values=dict(HOME, **values)) for i in range(n)]
        self.beat = 0.0
        self.sent = []

    def apply(self, cmds):
        for c in cmds:
            assert c["cmd"] == "set" and c["g"] == "flight"
            prefix, name = c["path"].rsplit("/", 1)
            m = next(m for m in self.models if m["path"] == prefix)
            m["values"][name] = c["value"]
            self.sent.append((self.beat, name, c["value"]))

    def run(self, pilot, beats, energy=0.5, phase="groove", style="flow", active=True, step=0.25):
        out = []
        for _ in range(int(beats / step)):
            self.beat += step
            cmds = pilot.tick(self.beat, 4.0, [dict(m, values=dict(m["values"])) for m in self.models], energy=energy, phase=phase,
                              style=style, active=active)
            self.apply(cmds)
            out += cmds
        return out


def moves(pilot):
    return [e for e in pilot.events if e["what"] == "move"]


def test_it_starts_a_slow_move_on_a_phrase_line_and_only_with_the_flight_controls():
    w, p = World(), fp.FlightPilot(seed=1)
    w.beat = 5.0
    assert w.run(p, 3.0) == []                                          # mid phrase: nothing yet
    cmds = w.run(p, 160.0)
    assert cmds and {c["path"].rsplit("/", 1)[1] for c in cmds} <= set(fp.CONTROLS) | {"glide"}
    first = moves(p)[0]
    assert first["move"] in fp.MOVES and first["clip"] == "model:m0" and first["why"] and first["bar"] % fp.PHRASE_BARS["flow"] == 0
    assert w.models[0]["values"]["glide"] >= fp.GLIDE                   # the camera smoothing is up before anything moves
    glide_at = next(b for b, n, v in w.sent if n == "glide")
    assert all(b >= glide_at for b, n, v in w.sent)
    assert len(moves(p)) >= 4 and len({m["move"] for m in moves(p)}) >= 2      # approaches, orbits, pull-backs: not one thing


def test_it_never_jumps():
    w, p = World(), fp.FlightPilot(seed=3)
    w.run(p, 256.0, energy=0.9, phase="build", style="peak")
    last = dict(HOME)
    seen = set()
    for beat, name, v in w.sent:
        if name == "glide":
            continue
        d = abs(v - last[name])
        assert d <= fp.STEP[name] + 1e-9, (beat, name, last[name], v)   # one small step per beat, never across the wrap
        last[name] = v
        seen.add(name)
        assert fp.RANGE[name][0] <= v <= fp.RANGE[name][1]
    assert {"close", "orbit"} <= seen
    per_beat = {}
    for beat, name, v in w.sent:
        per_beat.setdefault((math.floor(beat), name), []).append(v)
    assert all(len(v) == 1 for v in per_beat.values())                  # at most one step per control per beat


def test_a_model_that_flies_through_a_scene_or_does_not_play_is_left_alone():
    w, p = World(2), fp.FlightPilot(seed=1)
    w.models[0]["values"]["fly"] = 1                                    # fly-through mode: the close flight does not apply
    w.models[1]["playing"] = False
    assert w.run(p, 128.0) == [] and not moves(p)
    assert p.packet()["flying"] is None


def test_a_human_hand_on_any_flight_control_is_respected(monkeypatch):
    w, p = World(), fp.FlightPilot(seed=2)
    w.run(p, 40.0)
    assert moves(p)
    w.models[0]["values"]["aim_x"] = 0.77                               # the human moves one of them (any of them)
    n = len(w.sent)
    w.run(p, fp.HANDS_OFF_BARS * 4 - 8)
    assert len(w.sent) == n                                             # hands off: nothing more, and nothing is put back
    assert w.models[0]["values"]["aim_x"] == 0.77
    ev = [e for e in p.events if e["what"] == "hands_off"]
    assert len(ev) == 1 and ev[0]["control"] == "aim_x" and ev[0]["clip"] == "model:m0"
    assert "you" in p.packet()["reason"].lower()
    was = dict(w.models[0]["values"])
    w.run(p, 80.0)                                                      # later it flies again, from where the human left it
    assert len(w.sent) > n
    w.apply(p.restore(w.models))
    w.run(p, fp.LAND_BEATS + 2, active=False)
    assert p.held(w.models) == [] and w.models[0]["values"]["glide"] == HOME["glide"]     # the smoothing is the clip's own again
    assert was["aim_x"] == 0.77


def test_stopping_puts_the_clips_own_values_back_without_a_jump():
    w, p = World(close=0.2, orbit=-0.3, glide=0.1), fp.FlightPilot(seed=5)
    w.run(p, 100.0, energy=0.8, phase="build")
    away = {k: v for k, v in w.models[0]["values"].items() if abs(v - dict(HOME, close=0.2, orbit=-0.3, glide=0.1)[k]) > 1e-6}
    assert away and "glide" in away
    held = dict(p.held(w.models))
    assert held["clip/0/0/0/gen/close"] == 0.2 and held["clip/0/0/0/gen/glide"] == 0.1
    back = p.restore(w.models)
    w.apply(back)
    v = w.models[0]["values"]
    assert (v["close"], v["orbit"], v["aim_x"], v["aim_y"], v["graze"]) == (0.2, -0.3, 0.0, 0.0, 0.0)
    assert v["glide"] >= fp.GLIDE                                       # the smoothing stays up while the camera flies home
    assert p.landing()
    w.run(p, fp.LAND_BEATS + 2, active=False)
    assert w.models[0]["values"]["glide"] == 0.1 and not p.landing()    # ... then that too is the clip's own again
    assert [e["what"] for e in p.events][-1] == "restore"
    assert w.run(p, 64.0, active=False) == []


def test_restore_skips_what_the_human_moved_and_a_clip_that_stops_gets_its_values_back():
    w, p = World(2), fp.FlightPilot(seed=7)
    w.run(p, 100.0)
    flown = next(m for m in w.models if any(abs(m["values"][k] - HOME[k]) > 1e-6 for k in fp.CONTROLS))
    flown["playing"] = False                                            # its layer stopped, or another clip came on
    w.run(p, 8.0)
    assert all(abs(flown["values"][k] - HOME[k]) < 1e-9 for k in fp.CONTROLS)
    w.run(p, 100.0)
    other = next(m for m in w.models if m["playing"])
    other["values"]["close"] = 0.99
    back = p.restore(w.models)
    assert not [c for c in back if c["path"] == other["path"] + "/close"]


def test_not_active_means_no_moves_and_the_energy_shapes_the_choice():
    w, p = World(), fp.FlightPilot(seed=1)
    assert w.run(p, 100.0, active=False) == []
    calm, loud = fp.FlightPilot(seed=4), fp.FlightPilot(seed=4)
    wc, wl = World(), World()
    wc.run(calm, 400.0, energy=0.1, phase="break", style="calm")
    wl.run(loud, 400.0, energy=0.95, phase="drop", style="peak")
    assert len(moves(loud)) > len(moves(calm))                          # calm phrases are longer

    def time_near(w):
        """Share of the beats the camera was close to the model."""
        close, near, at = 0.0, 0, 0.0
        for beat, n, v in w.sent + [(400.0, "close", 0.0)]:
            if n == "close":
                near += (beat - at) if close > 0.45 else 0
                close, at = v, beat
        return near / 400.0
    assert time_near(wl) > time_near(wc) + 0.1                           # loud music keeps the camera in, quiet music out
    assert max(v for _, n, v in wl.sent if n == "close") > max([v for _, n, v in wc.sent if n == "close"] or [0.0])


# ---------------------------------------------------------------- in the engine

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


def lines(eng):
    eng.log.flush()
    return [json.loads(ln) for p in sorted(Path(eng.log.folder).glob("session_*.jsonl")) for ln in p.read_text("utf-8").splitlines()]


def model_show(eng):
    eng.submit(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=dict(id="model:ship", name="ship", beats=4, frames=1, fps=60)), source="panel")
    eng.submit(dict(cmd="slot_set", deck=0, layer=1, column=0, clip=dict(id="c1", name="Loop", beats=4, frames=48, fps=24)), source="panel")
    run(eng, 0.1)
    assert eng.comp.decks[0].slots[(0, 0)].clip_id == "model:ship"
    eng.submit(dict(cmd="set", path="clip/0/0/0/gen/close", value=0.1), source="panel")
    eng.submit(dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), source="panel")
    run(eng, 0.5)


def gen(eng, name):
    return eng.comp.decks[0].slots[(0, 0)].gen.base(name)


def test_the_full_show_flies_a_playing_model_and_puts_it_back_when_it_stops(env):
    model_show(env)
    assert env.live()["showpilot"]["flight"] is True and env.live()["flight"]["flying"] is None
    env.submit(dict(cmd="showpilot", on=True, style="flow", scene_bars=32, layers=[0]), source="panel")
    run(env, 60.0)
    flown = {k: gen(env, k) for k in fp.CONTROLS}
    assert any(abs(flown[k] - (0.1 if k == "close" else 0.0)) > 1e-3 for k in fp.CONTROLS) and gen(env, "glide") >= fp.GLIDE
    pk = env.live()["flight"]
    assert pk["on"] is True and pk["flying"] == "model:ship" and pk["move"] in fp.MOVES and pk["reason"]
    rows = lines(env)
    fl = [r for r in rows if r["kind"] == "flight"]
    assert fl and fl[0]["actor"] == dict(kind="showpilot", part="flight") and fl[0]["what"] == "move" and fl[0]["move"] in fp.MOVES
    assert fl[0]["clip"] == "model:ship" and fl[0]["why"] and 0.0 <= fl[0]["energy"] <= 1.0 and isinstance(fl[0]["targets"], dict)
    mine = [r for r in rows if r["kind"] == "cmd" and r["actor"].get("part") == "flight"]
    assert mine and all(r["actor"]["kind"] == "showpilot" and r["cmd"]["path"].startswith("clip/0/0/0/gen/") and r["ok"] for r in mine)
    assert env.live()["showpilot"]["paused_by_operator"] is False        # its own moves are not the operator's hand
    saved = env._show_json() if hasattr(env, "_show_json") else None
    if saved is not None:                                               # a save holds the clip's own values, not the flight
        g = saved["decks"][0]["slots"]["0:0"]["gen"]
        assert json.dumps(g).count("0.1") >= 1 and abs(_base(g, "close") - 0.1) < 1e-9 and abs(_base(g, "glide") - 0.4) < 1e-9
    env.submit(dict(cmd="showpilot", on=False), source="panel")
    run(env, (fp.LAND_BEATS + 4) / 2.0)
    assert abs(gen(env, "close") - 0.1) < 1e-9 and all(abs(gen(env, k)) < 1e-9 for k in ("aim_x", "aim_y", "orbit", "graze"))
    assert abs(gen(env, "glide") - 0.4) < 1e-9
    assert [r["what"] for r in lines(env) if r["kind"] == "flight"][-1] == "restore"


def _base(g, name):
    node = g["params"][name] if "params" in g else g[name]
    return node["base"] if isinstance(node, dict) else node


def test_the_switch_keeps_the_full_show_off_the_camera(env):
    model_show(env)
    env.submit(dict(cmd="showpilot", on=True, style="flow", scene_bars=32, layers=[0], flight=False), source="panel")
    run(env, 60.0)
    assert env.live()["showpilot"]["flight"] is False and env.live()["flight"]["on"] is False
    assert abs(gen(env, "close") - 0.1) < 1e-9 and abs(gen(env, "glide") - 0.4) < 1e-9
    assert not [r for r in lines(env) if r["kind"] == "flight"]
    with pytest.raises(ValueError):
        sp.clean_config(dict(on=True, flight="yes"))


def test_a_hand_on_a_flight_control_stops_the_flight_and_is_logged(env):
    model_show(env)
    env.submit(dict(cmd="showpilot", on=True, style="flow", scene_bars=32, layers=[0], resume_after_bars=8), source="panel")
    run(env, 40.0)
    env.submit(dict(cmd="set", path="clip/0/0/0/gen/orbit", value=0.5), source="midi")
    run(env, 1.0)
    assert env.live()["showpilot"]["paused_by_operator"] is True
    run(env, 30.0)                                                      # the show resumes after 8 bars; the camera stays the human's
    assert abs(gen(env, "orbit") - 0.5) < 1e-9
    off = [r for r in lines(env) if r["kind"] == "flight" and r["what"] == "hands_off"]
    assert len(off) == 1 and off[0]["control"] == "orbit"


def test_with_the_copilot_alone_only_a_model_from_a_taken_idea_is_flown(env):
    model_show(env)
    env.submit(dict(cmd="copilot", on=True, every_bars=4, source="pilot", expire_bars=4), source="panel")
    run(env, 50.0)
    assert abs(gen(env, "close") - 0.1) < 1e-9 and not [r for r in lines(env) if r["kind"] == "flight"]   # the human's own launch: never
    env._flight_ok.add((0, 0, 0))                                       # (as when the human pressed GO on an idea that holds it)
    run(env, 50.0)
    assert [r for r in lines(env) if r["kind"] == "flight" and r["what"] == "move"]
    env.submit(dict(cmd="copilot", on=False), source="panel")
    run(env, (fp.LAND_BEATS + 4) / 2.0)
    assert abs(gen(env, "close") - 0.1) < 1e-9 and abs(gen(env, "glide") - 0.4) < 1e-9


# ---- the model flies in front while the Full show changes the scenes behind it

def backdrop_show(eng, model_layer=2):
    """Loops on layers 0 and 1 (four columns), a 3D model on its own layer, everything in column 0 playing."""
    for l in (0, 1):
        for c in range(4):
            eng.submit(dict(cmd="slot_set", deck=0, layer=l, column=c, clip=dict(id=f"c{l}{c}", name=f"Loop {l} {c}", beats=4, frames=48, fps=24)), source="panel")
    eng.submit(dict(cmd="slot_set", deck=0, layer=model_layer, column=0, clip=dict(id="model:ship", name="ship", beats=4, frames=1, fps=60)), source="panel")
    run(eng, 0.1)
    for l in (0, 1, model_layer):
        eng.submit(dict(cmd="launch_cell", deck=0, layer=l, column=0, unit="now"), source="panel")
    run(eng, 0.5)
    assert cell(eng, model_layer) == 0


def cell(eng, layer):
    v = eng.live()["transport"]["playing"].get(str(layer))
    return v["cell"][1] if v and v.get("cell") else None


def watch(eng, seconds, model_layer=2):
    seen = dict(scenes=set(), model=set())
    for _ in range(int(seconds * 2)):
        run(eng, 0.5)
        seen["scenes"].add((cell(eng, 0), cell(eng, 1)))
        seen["model"].add(cell(eng, model_layer))
    return seen


def test_the_scenes_change_behind_a_model_in_flight_and_the_model_is_not_cut_away(env):
    backdrop_show(env)
    env.submit(dict(cmd="showpilot", on=True, style="flow", scene_bars=4), source="panel")
    seen = watch(env, fp.HOLD_BARS * 2.0 - 4.0)                         # 120 BPM: a bar is two seconds
    assert seen["model"] == {0}                                         # the model played the whole time
    assert len(seen["scenes"]) >= 3                                     # ... while the layers behind it changed scenes
    rows = lines(env)
    moves = [r for r in rows if r["kind"] == "flight" and r["what"] == "move"]
    assert len(moves) >= 2 and all(r["clip"] == "model:ship" for r in moves)
    flown = [r for r in rows if r["kind"] == "cmd" and r["actor"].get("part") == "flight"]
    assert flown and all(r["cmd"]["path"].startswith("clip/0/2/0/gen/") for r in flown)
    launched = [r["cmd"] for r in rows if r["kind"] == "cmd" and r["actor"]["kind"] == "showpilot" and r["cmd"]["cmd"] == "cue_column"]
    assert launched == []                                               # scene by scene, cell by cell: never the whole column
    assert env.live()["flight"]["holding"] == [2]
    assert env.live()["showpilot"]["paused_by_operator"] is False


def test_after_the_hold_the_full_show_may_change_the_model_and_its_values_come_back(env):
    backdrop_show(env)
    env.submit(dict(cmd="slot_set", deck=0, layer=2, column=1, clip=dict(id="c21", name="Loop 2 1", beats=4, frames=48, fps=24)), source="panel")
    env.submit(dict(cmd="showpilot", on=True, style="flow", scene_bars=4), source="panel")
    seen = watch(env, fp.HOLD_BARS * 2.0 - 4.0)
    assert seen["model"] == {0}
    watch(env, 8.0)
    assert env.live()["flight"]["holding"] == []                        # the hold is over: the layer is the Full show's again
    later = watch(env, 120.0)
    if later["model"] != {0}:                                           # it chose to change it: the clip's own camera is back
        run(env, (fp.LAND_BEATS + 4) / 2.0)
        g = env.comp.decks[0].slots[(2, 0)].gen
        if cell(env, 2) != 0:
            assert all(abs(g.base(k)) < 1e-9 for k in ("aim_x", "aim_y", "orbit", "graze"))


def test_a_model_on_a_layer_the_full_show_leaves_alone_is_flown_too(env):
    backdrop_show(env)
    env.submit(dict(cmd="showpilot", on=True, style="flow", scene_bars=4, layers=[0, 1]), source="panel")
    seen = watch(env, 150.0)
    assert seen["model"] == {0} and len(seen["scenes"]) >= 3            # never its layer, however long
    assert [r for r in lines(env) if r["kind"] == "flight" and r["what"] == "move"]


def test_the_hold_ends_with_the_switch(env):
    backdrop_show(env)
    env.submit(dict(cmd="showpilot", on=True, style="flow", scene_bars=4, flight=False), source="panel")
    run(env, 4.0)
    assert env.live()["flight"]["holding"] == [] and env.showpilot.keep == frozenset()


# ================================================================== after the second review (2026-12-14)

def test_a_hand_on_one_control_gives_up_that_control_only(env):
    model_show(env)
    env.submit(dict(cmd="showpilot", on=True, style="flow", scene_bars=32, layers=[0], resume_after_bars=8), source="panel")
    key = env.comp.decks[0].slots[(0, 0)].uid or id(env.comp.decks[0].slots[(0, 0)])
    other = None
    for _ in range(300):                                                # until the camera is well away from the clip's own place
        run(env, 2.0)
        other = next((n for n in ("orbit", "aim_x", "aim_y", "graze") if (key, n) in env.flight._mine), None)
        if abs(gen(env, "close") - 0.1) > 0.05 and gen(env, "glide") >= fp.GLIDE and other:
            break
    flown = gen(env, "close")
    assert abs(flown - 0.1) > 0.05 and other
    hand = 0.9 if gen(env, other) < 0.5 else 0.2
    env.submit(dict(cmd="set", path=f"clip/0/0/0/gen/{other}", value=hand), source="midi")
    run(env, 1.5)
    assert abs(gen(env, "close") - flown) < 1e-6 and abs(gen(env, other) - hand) < 1e-9      # nothing is put back under the hand
    saved = env._show_json()["decks"][0]["slots"]["0:0"]["gen"]
    assert abs(_base(saved, "close") - 0.1) < 1e-9 and abs(_base(saved, "glide") - 0.4) < 1e-9   # a save holds the clip's own camera ...
    assert abs(_base(saved, other) - hand) < 1e-9                                                # ... and the value the hand set
    off = [r for r in lines(env) if r["kind"] == "flight" and r["what"] == "hands_off"]
    assert len(off) == 1 and off[0]["control"] == other
    env.submit(dict(cmd="showpilot", on=False), source="panel")
    run(env, (fp.LAND_BEATS + 4) / 2.0)
    assert abs(gen(env, "close") - 0.1) < 1e-9 and abs(gen(env, "glide") - 0.4) < 1e-9 and abs(gen(env, other) - hand) < 1e-9
    assert not env.flight._mine and not env.flight._homes


def test_loading_a_show_ends_the_flight_and_every_hold(env):
    backdrop_show(env)
    env.submit(dict(cmd="showpilot", on=True, style="flow", scene_bars=4), source="panel")
    env.submit(dict(cmd="copilot", on=True, every_bars=4), source="panel")
    run(env, 30.0)
    env._flight_ok.add((0, 2, 0))                                       # as if a taken idea had brought the model on
    assert env.flight._mine and env.showpilot.keep == frozenset({2}) and env._flight_hold
    env.submit(dict(cmd="show_new"), source="panel")
    run(env, 0.2)
    fl = env.flight
    assert not fl._mine and not fl._homes and not fl._landing and not fl._blocked and fl._flying is None
    assert env.showpilot.keep == frozenset() and env._flight_hold == {} and env._flight_ok == set()
    pk = env.live()["flight"]
    assert pk["flying"] is None and pk["holding"] == [] and pk["on"] is False and pk["reason"] == ""
    n = len([r for r in lines(env) if r["kind"] == "flight" or (r["kind"] == "cmd" and r["actor"].get("part") == "flight")])
    run(env, 20.0)                                                      # nothing of the old flight reaches the new show
    assert len([r for r in lines(env) if r["kind"] == "flight" or (r["kind"] == "cmd" and r["actor"].get("part") == "flight")]) == n
    assert not env.live()["errors"]


def test_a_step_starts_from_where_the_control_is_so_a_lost_command_is_no_jump():
    w, p = World(), fp.FlightPilot(seed=3)

    def snap():
        return [dict(m, values=dict(m["values"])) for m in w.models]
    checked = 0
    for _ in range(600):
        w.beat += 1.0
        cmds = p.tick(w.beat, 4.0, snap())
        if cmds and all(c["path"].rsplit("/", 1)[1] in fp.CONTROLS for c in cmds):
            real = dict(w.models[0]["values"])                          # these commands are lost on the way
            w.beat += 1.0
            again = p.tick(w.beat, 4.0, snap())
            for c in again:
                name = c["path"].rsplit("/", 1)[1]
                if name in fp.CONTROLS:
                    assert abs(c["value"] - real[name]) <= fp.STEP[name] + 1e-9
                    checked += 1
            w.apply(again)
            continue
        w.apply(cmds)
    assert checked > 20 and not [e for e in p.events if e["what"] == "hands_off"]


def test_the_orbit_can_be_kept_near_the_front_of_the_model():
    """`orbit_reach` (1.0: all the way round) holds the camera's orbit near where the model faces it: a theme show's
    chapters keep faces in view."""
    w, p = World(), fp.FlightPilot(seed=3)
    assert p.orbit_reach == 1.0
    p.orbit_reach = 0.2
    orbits = []
    for _ in range(40):
        w.run(p, 32.0, style="flow")
        orbits.append(w.models[0]["values"]["orbit"])
    assert any(abs(o) > 0.05 for o in orbits) and all(abs(o) <= 0.2 + 1e-9 for o in orbits), (min(orbits), max(orbits))
