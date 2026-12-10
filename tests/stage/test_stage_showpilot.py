"""stage.showpilot: the Full show autopilot. Energy model, scene choice, bar-grid timing, operator hand-back, safety, the
engine command and live packet, and every emitted command run through the real engine. No AI service is ever called."""
import json
import math
import sys
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import library as lk_lib  # noqa: E402
from loopkit import sidecar as lk_sc  # noqa: E402
from stage import engine as se  # noqa: E402
from stage import library as sl  # noqa: E402
from stage import showpilot as sp  # noqa: E402
from stage.clock import Clock  # noqa: E402

FEATURE_KEYS = ["level", "low", "mid", "high", "flux", "silence", "stale", "kick", "snare", "hat", "onset",
                "kick_n", "snare_n", "hat_n", "onset_n"] + [f"band{i}" for i in range(8)]


# ================================================================ helpers (pure)

def layers(n=4, **kw):
    return [dict(dict(fx=False, ignore=False, opacity=1.0, effects=[]), **kw) for _ in range(n)]


def state(cells=(), n=4, columns=8, playing=None, library=None, lays=None):
    return dict(deck=0, columns=columns, layers=lays or layers(n), cells=[list(c) for c in cells], playing=dict(playing or {}),
                library=list(library or []))


def loud(beat):
    return dict(level=0.8, kick_n=float(math.floor(beat) + 1))


def quiet(beat):
    return dict(level=0.1, kick_n=0.0)


class Sim:
    """Drives a pilot frame by frame and plays what it launches (instantly, which is enough for choosing scenes)."""

    def __init__(self, pilot, st, fps=8, bpb=4):
        self.p, self.st, self.fps, self.bpb = pilot, st, fps, bpb
        self.k, self.log, self.ops = 0, [], 0
        self._cue = {}

    @property
    def beat(self):
        return self.k / self.fps

    def run(self, bars, audio=loud):
        for _ in range(int(bars * self.bpb * self.fps)):
            b = self.beat
            cmds = self.p.tick(b, self.bpb, audio(b), self.st, operator_commands=self.ops)
            if cmds:
                self.log.append((b, cmds))
                self.apply(cmds)
            self.k += 1
        return self

    def apply(self, cmds):
        cells = {(c[0], c[1]): c[2] for c in self.st["cells"]}
        for c in cmds:
            n = c["cmd"]
            if n == "cue_column":
                self._cue = {l: (c["column"] if (l, c["column"]) in cells else None) for l in range(len(self.st["layers"]))}
            elif n == "cue_only":
                self._cue = {l: None for l in range(len(self.st["layers"]))}
                self._cue[c["layer"]] = c["column"]
            elif n == "cue_cell":
                self._cue[c["layer"]] = c["column"]
            elif n == "uncue":
                self._cue.pop(c["layer"], None)
            elif n == "go":
                for l, col in self._cue.items():
                    if col is None:
                        self.st["playing"].pop(str(l), None)
                    else:
                        self.st["playing"][str(l)] = col
                self._cue = {}
            elif n == "slot_from_library":
                rec = next(r for r in self.st["library"] if r["id"] == c["clip_id"])
                self.st["cells"].append([c["layer"], c["column"], rec["id"], rec.get("name")])
            elif n == "set":
                parts = c["path"].split("/")
                lay = self.st["layers"][int(parts[1])]
                if parts[2] == "opacity":
                    lay["opacity"] = c["value"]
                else:
                    lay["effects"][int(parts[3])]["mix"] = c["value"]

    def gos(self):
        return [(b, c) for b, cmds in self.log for c in cmds if c["cmd"] == "go"]

    def scenes(self):
        """The scene each GO launched: the column (cue_column) or the sorted cells."""
        out = []
        for b, cmds in self.log:
            names = [c["cmd"] for c in cmds]
            if "go" not in names:
                continue
            col = next((c for c in cmds if c["cmd"] == "cue_column"), None)
            out.append(("col", col["column"]) if col else ("cells", tuple(sorted((c["layer"], c["column"]) for c in cmds
                                                                                  if c["cmd"] in ("cue_only", "cue_cell")))))
        return out


def pilot(**cfg):
    p = sp.ShowPilot(seed=cfg.pop("seed", 0))
    p.configure(dict(dict(cmd="showpilot", on=True), **cfg))
    return p


PREPARED = [(l, c, f"clip-{l}-{c}", f"Clip {l} {c}") for c in range(4) for l in range(2)]


# ================================================================ energy model

def feed(m, beats, level, kicks):
    out = None
    for _ in range(beats):
        out = m.feed_beat(level, kicks)
    return out


def test_energy_quiet_is_low_and_loud_with_kicks_is_high():
    m = sp.EnergyModel()
    r = feed(m, 16, 0.1, 0)
    assert r["energy"] < 0.15 and r["phase"] == "calm" and not r["drop"]
    m2 = sp.EnergyModel()
    r = feed(m2, 16, 0.9, 1)
    assert r["energy"] > 0.85 and r["phase"] == "groove"


def test_energy_is_smoothed_not_jumpy():
    m = sp.EnergyModel()
    feed(m, 8, 0.1, 0)
    r = m.feed_beat(1.0, 1)
    assert r["energy"] < 0.5 and r["raw"] > 0.7


def test_build_is_detected_on_a_rising_level():
    m = sp.EnergyModel()
    feed(m, 8, 0.2, 1)
    seen = []
    for k in range(24):                                   # 6 bars, the level climbs
        seen.append(m.feed_beat(0.2 + 0.03 * k, 1)["building"])
    assert seen[-1] and m.phase in ("build",)
    m2 = sp.EnergyModel()
    assert not any(feed(m2, 1, 0.5, 1)["building"] for _ in range(32))      # steady music is never a build


def test_drop_after_a_build_with_kicks():
    m = sp.EnergyModel()
    feed(m, 8, 0.1, 1)
    for k in range(20):
        assert not m.feed_beat(0.1 + 0.02 * k, 1)["drop"]
    assert m.building
    r = m.feed_beat(1.0, 1)
    assert r["drop"] and r["phase"] == "drop"


def test_drop_when_the_kick_returns_after_a_break():
    m = sp.EnergyModel()
    feed(m, 16, 0.7, 1)
    r = feed(m, 12, 0.4, 0)                               # 3 bars without a kick: a break
    assert r["in_break"] and r["phase"] == "break" and not r["drop"]
    r = m.feed_beat(0.7, 1)
    assert r["drop"]


def test_no_drop_without_a_build_or_break_and_drops_have_a_cooldown():
    m = sp.EnergyModel()
    feed(m, 8, 0.2, 1)
    assert not m.feed_beat(1.0, 1)["drop"]                 # a jump alone is no drop
    m = sp.EnergyModel()
    feed(m, 16, 0.7, 1)
    feed(m, 12, 0.4, 0)
    assert m.feed_beat(0.7, 1)["drop"]
    feed(m, 9, 0.4, 0)
    assert not m.feed_beat(0.7, 1)["drop"]                 # within 16 beats of the last drop


def test_clip_energy_from_tags_and_palette():
    assert sp.clip_energy(["calm", "water"]) < 0.4 < 0.6 < sp.clip_energy(["fire", "strobe"])
    assert sp.clip_energy([], ["#ffee00", "#ff00aa"]) > sp.clip_energy([], ["#101018", "#202020"])
    assert sp.clip_energy([]) == 0.5


# ================================================================ timing on the bar grid

def test_scenes_change_on_the_phrase_grid_with_go_on_the_bar():
    s = Sim(pilot(scene_bars=8, style="flow"), state(PREPARED, playing={"0": 0, "1": 0}))
    s.run(38, audio=lambda b: dict(level=0.5, kick_n=float(math.floor(b) + 1)))
    gos = s.gos()
    assert len(gos) == 4                                   # sent in bars 7, 15, 23 and 31
    for beat, c in gos:
        assert c["unit"] == "bar" and c["transition"]["kind"] == "fade"
        bar = math.floor(beat / 4)
        assert (bar + 1) % 8 == 0, f"GO sent in bar {bar}: it must land on a multiple of 8 bars"
    assert s.p.packet()["next_change_in_bars"] is not None


def test_first_scene_comes_at_once_when_nothing_plays():
    s = Sim(pilot(scene_bars=16), state(PREPARED))
    s.run(1)
    assert s.gos() and s.gos()[0][0] < 1.0


def test_a_drop_brings_the_change_forward_to_the_next_bar():
    s = Sim(pilot(scene_bars=32, style="peak"), state(PREPARED, playing={"0": 0, "1": 0}))

    def music(b):                                          # groove, then a break of 3 bars from bar 6, kick back at bar 9
        br = math.floor(b / 4)
        kick = not (6 <= br < 9)
        return dict(level=0.7 if kick else 0.4, kick_n=float(math.floor(b) + 1 if kick else 25))
    s.run(12, audio=music)
    gos = s.gos()
    assert gos, "the drop changed nothing"
    beat, c = gos[0]
    assert 36 <= beat < 40 and c["transition"]["kind"] == "cut"           # in bar 9, landing on bar 10
    assert s.p.packet()["next_change_in_bars"] > 2                          # the next change is back on the 32-bar grid
    assert any(r.startswith("drop") for r in [s.p.reason])


def test_scene_bars_change_replans_on_the_new_grid():
    p = pilot(scene_bars=32)
    s = Sim(p, state(PREPARED, playing={"0": 0}))
    s.run(2)
    p.configure(dict(cmd="showpilot", on=True, scene_bars=4))
    s.run(4)
    assert s.gos() and all((math.floor(b / 4) + 1) % 4 == 0 for b, _ in s.gos())


# ================================================================ scene choice

def test_prepared_columns_are_used_and_never_repeat_inside_the_history():
    s = Sim(pilot(scene_bars=4), state(PREPARED, playing={"0": 0, "1": 0}))
    s.run(80)
    sc = s.scenes()
    assert len(sc) >= 18 and all(k[0] == "col" for k in sc)
    for i in range(1, len(sc)):
        window = sc[max(0, i - 3):i]                      # 4 columns: a window of 3 is always possible
        assert sc[i] not in window, (i, sc)


def test_layers_restriction_composes_with_cells_and_uncues_the_rest():
    s = Sim(pilot(scene_bars=4, layers=[1]), state(PREPARED, playing={"0": 0, "1": 0}))
    s.run(12)
    for b, cmds in s.log:
        for c in cmds:
            assert c["cmd"] != "cue_column"
            if c["cmd"] in ("cue_only", "cue_cell"):
                assert c["layer"] == 1
        if any(c["cmd"] == "go" for c in cmds):
            assert {c["layer"] for c in cmds if c["cmd"] == "uncue"} == {0, 2, 3}


def test_effect_and_ignore_column_layers_are_left_alone():
    lays = layers(4)
    lays[2]["fx"] = True
    lays[3]["ignore"] = True
    cells = [(l, c, f"x{l}{c}", "x") for l in (0, 1, 3) for c in range(3)]
    s = Sim(pilot(scene_bars=4, layers=None), state(cells, lays=lays))
    s.run(20)
    assert s.gos()
    for _, cmds in s.log:
        for c in cmds:
            assert c.get("layer") not in (2, 3), c
            assert not c.get("path", "").startswith(("layer/2/", "layer/3/")), c


def lib_rec(i, tags, palette=("#336699",)):
    return dict(id=f"lib-{i}", tags=list(tags), palette=list(palette), name=f"lib {i}", clip=dict(id=f"lib-{i}", name="x", beats=4.0, frames=48, fps=24.0))


def test_a_sparse_deck_gets_library_clips_in_empty_cells_of_allowed_layers():
    lib = [lib_rec(i, ["water", "blue"]) for i in range(6)]
    s = Sim(pilot(scene_bars=4, layers=[0, 2]), state([], library=lib))
    s.run(12)
    placed = [c for _, cmds in s.log for c in cmds if c["cmd"] == "slot_from_library"]
    assert placed and all(c["layer"] in (0, 2) for c in placed)
    cells = {(c["layer"], c["column"]) for c in placed}
    assert len(cells) == len(placed)                        # never twice in one cell
    assert len({c["clip_id"] for c in placed}) == len(placed)
    first = s.log[0][1]
    names = [c["cmd"] for c in first]
    assert names.index("slot_from_library") < names.index("cue_only") < names.index("go")
    cue = next(c for c in first if c["cmd"] == "cue_only")
    pl = next(c for c in first if c["cmd"] == "slot_from_library")
    assert (cue["layer"], cue["column"]) == (pl["layer"], pl["column"])     # the new clip is in the scene


def test_placement_stops_once_the_deck_is_no_longer_sparse():
    lib = [lib_rec(i, ["x"]) for i in range(30)]
    s = Sim(pilot(scene_bars=4), state([], library=lib))
    s.run(80)
    placed = [c for _, cmds in s.log for c in cmds if c["cmd"] == "slot_from_library"]
    assert len(placed) == sp.SPARSE_CELLS


def test_an_empty_deck_and_library_says_so():
    s = Sim(pilot(), state([]))
    s.run(4)
    assert not s.gos() and "nothing to play" in s.p.reason


def column(scene):
    return scene[1] if scene[0] == "col" else scene[1][0][1]


def test_low_energy_prefers_calm_clips_and_coherent_ones():
    calm = [(0, c, f"calm{c}", "calm water slow") for c in range(3)]
    wild = [(0, c, f"wild{c}", "fire strobe neon") for c in range(3, 6)]
    picks = {"calm": 0, "wild": 0}
    for seed in range(20):
        s = Sim(pilot(scene_bars=4, style="calm", seed=seed), state(calm + wild))
        s.run(1, audio=quiet)
        picks["calm" if column(s.scenes()[0]) < 3 else "wild"] += 1
    assert picks["calm"] >= 17, picks
    picks = {"calm": 0, "wild": 0}
    for seed in range(20):
        s = Sim(pilot(scene_bars=4, style="peak", seed=seed), state(calm + wild, playing={"0": 0}))
        s.run(4, audio=lambda b: dict(level=1.0, kick_n=float(math.floor(b) + 1)))      # loud for 3 bars, then the change
        picks["calm" if column(s.scenes()[0]) < 3 else "wild"] += 1
    assert picks["wild"] >= 17, picks


def test_coherence_with_what_plays():
    cells = [(0, 0, "a", "ocean waves"), (1, 0, "b", "ocean water"), (1, 1, "c", "city lights"), (1, 2, "d", "ocean blue")]
    ocean = 0
    for seed in range(20):
        p = pilot(scene_bars=4, style="flow", layers=[1], seed=seed)
        s = Sim(p, state(cells, playing={"0": 0, "1": 0}))
        s.run(4, audio=lambda b: dict(level=0.3, kick_n=0.0))
        ocean += column(s.scenes()[0]) == 2              # not what already plays (column 0), and closer than the city
    assert ocean >= 14, ocean


def test_runs_are_repeatable_for_a_seed():
    a = Sim(pilot(scene_bars=4, seed=7), state(PREPARED)).run(30)
    b = Sim(pilot(scene_bars=4, seed=7), state(PREPARED)).run(30)
    assert a.log == b.log


# ================================================================ breathing, safety

def all_cmds(s):
    return [c for _, cmds in s.log for c in cmds]


def test_breathing_is_small_slow_and_never_touches_master_or_flashy_things():
    lays = layers(3)
    lays[0]["effects"] = [dict(kind="glow", enabled=True, mix=1.0), dict(kind="strobe", enabled=True, mix=1.0),
                          dict(kind="invert", enabled=True, mix=1.0)]
    lays[1]["opacity"] = 0.2                               # the operator faded it down: left alone
    cells = [(l, c, f"c{l}{c}", "x") for l in range(3) for c in range(4)]
    s = Sim(pilot(scene_bars=8, style="peak"), state(cells, lays=lays))
    s.run(64)
    sets = [(b, c) for b, cmds in s.log for c in cmds if c["cmd"] == "set"]
    assert len(sets) > 40
    per_beat = {}
    for b, c in sets:
        per_beat[math.floor(b)] = per_beat.get(math.floor(b), 0) + 1
        p = c["path"]
        assert p.startswith("layer/") and not p.startswith("layer/1/opacity")
        assert p not in ("layer/0/fx/1/mix", "layer/0/fx/2/mix")
        if p.endswith("opacity"):
            assert sp.OPACITY_FLOOR <= c["value"] <= 1.0
        else:
            assert sp.MIX_FLOOR <= c["value"] <= 1.0
    assert max(per_beat.values()) == 1
    last = {}
    for b, c in sets:                                      # each step is small
        if c["path"] in last:
            assert abs(c["value"] - last[c["path"]]) <= sp.STEP["peak"] + 1e-9
        last[c["path"]] = c["value"]


def test_every_emitted_command_is_on_the_short_safe_list():
    lib = [lib_rec(i, ["fire"]) for i in range(10)]
    lays = layers(4)
    lays[0]["effects"] = [dict(kind="glow", enabled=True, mix=0.9)]
    s = Sim(pilot(scene_bars=4, style="peak"), state([(0, 0, "a", "a")], lays=lays, library=lib))

    def music(b):
        br = math.floor(b / 4)
        return dict(level=(br % 7) / 7, kick_n=float(math.floor(b) + 1 if br % 5 else 0))
    s.run(120, audio=music)
    cmds = all_cmds(s)
    assert cmds
    text = json.dumps(cmds).lower()
    for bad in ("comp/", "master", "blackout", "flash", "strobe", "crossfade", "macro", "settings", "show_"):
        assert bad not in text
    assert {c["cmd"] for c in cmds} <= sp.EMITS


def test_switching_off_restores_what_it_varied():
    lays = layers(1)
    s = Sim(pilot(scene_bars=8), state([(0, 0, "a", "a"), (0, 1, "b", "b")], lays=lays, n=1))
    s.run(6)
    assert s.st["layers"][0]["opacity"] < 1.0 or any(c["cmd"] == "set" for c in all_cmds(s))
    back = s.p.configure(dict(cmd="showpilot", on=False))
    assert back == [] or back == [dict(cmd="set", path="layer/0/opacity", value=1.0, g="showpilot")]
    assert s.p.packet()["on"] is False and s.p.tick(100.0, 4, {}, s.st) == []


# ================================================================ operator hand-back

def test_operator_input_pauses_and_resumes_after_quiet_bars():
    s = Sim(pilot(scene_bars=4, resume_after_bars=8), state(PREPARED))
    s.run(2)
    n = len(s.log)
    s.ops += 1                                             # the operator touched something
    s.run(1)
    pk = s.p.packet()
    assert pk["paused_by_operator"] and "you took the controls" in pk["reason"].lower()
    assert len(s.log) == n
    s.run(6)
    assert len(s.log) == n and s.p.paused                # 7 bars quiet: still paused
    s.run(4)
    assert not s.p.paused and len(s.log) > n


def test_touches_while_paused_restart_the_quiet_count_and_zero_means_stay_paused():
    s = Sim(pilot(scene_bars=4, resume_after_bars=8), state(PREPARED))
    s.run(1)
    s.ops += 1
    s.run(6)
    s.ops += 1
    s.run(6)
    assert s.p.paused
    s2 = Sim(pilot(scene_bars=4, resume_after_bars=0), state(PREPARED))
    s2.run(1)
    s2.ops += 1
    s2.run(40)
    assert s2.p.paused
    s2.p.configure(dict(cmd="showpilot", on=True))       # pressing it again takes it back
    assert not s2.p.paused


# ================================================================ config and AI hook

@pytest.mark.parametrize("bad", [dict(), dict(on="yes"), dict(on=True, style="wild"), dict(on=True, scene_bars=5),
                                 dict(on=True, scene_bars=True), dict(on=True, resume_after_bars=4), dict(on=True, layers=[]),
                                 dict(on=True, layers=[-1]), dict(on=True, layers="0"), dict(on=True, ai=1), dict(on=True, extra=1)])
def test_config_is_checked(bad):
    p = sp.ShowPilot()
    with pytest.raises(ValueError):
        p.configure(dict(bad, cmd="showpilot"))
    assert p.on is False and p.style == "flow"


def test_ai_direction_is_asked_for_and_applied_on_the_next_scene():
    p = pilot(scene_bars=4, style="calm", ai=True)
    cells = [(0, c, f"k{c}", "calm water") for c in range(3)] + [(0, c, f"f{c}", "fire") for c in range(3, 6)]
    s = Sim(p, state(cells))
    s.run(1, audio=quiet)
    want = p.wants_direction()
    assert want and want["style"] == "calm" and p.wants_direction() is None
    p.set_direction({"style": "peak", "tags": ["fire"], "mood": "wild, hot", "junk": 1})
    assert p.packet()["direction"] == {"style": "peak", "tags": ["fire"], "mood": ["wild", "hot"]}
    s.run(8, audio=quiet)
    later = s.scenes()[1:]
    assert later and all(column(k) >= 3 for k in later)            # fire clips now
    assert all(c["transition"]["beats"] == 1 for _, c in s.gos()[1:])     # peak's transition


def test_without_ai_no_direction_is_wanted():
    p = pilot(scene_bars=4)
    Sim(p, state(PREPARED)).run(20)
    assert p.wants_direction() is None
    p.set_direction({"style": "peak"})
    assert p.packet()["direction"] is None and p.effective_style() == "flow"


# ================================================================ engine (headless)

class FakeNow:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeAnalyzer:
    def __init__(self):
        self.f = {k: 0.0 for k in FEATURE_KEYS}

    def features(self):
        return dict(self.f)


@pytest.fixture
def env(tmp_path):
    now = FakeNow()
    an = FakeAnalyzer()
    root = tmp_path / "lib"
    root.mkdir()
    eng = se.Engine(root, tmp_path / "state", analyzer=an, clock=Clock(bpm=120.0, now=now), now=now)
    eng.now, eng.an, eng.root = now, an, root
    yield eng
    eng.close()


def run(eng, seconds, dt=1 / 30, music=True):
    for _ in range(int(seconds / dt)):
        eng.now.t += dt
        if music:
            eng.an.f["level"] = 0.6
            eng.an.f["kick_n"] = float(math.floor(eng.clock.state().beat))
        eng.frame(dt)


def fill(eng, cols=4, layers_=2):
    for l in range(layers_):
        for c in range(cols):
            eng.submit(dict(cmd="slot_set", deck=0, layer=l, column=c, clip=dict(id=f"c{l}{c}", name=f"C {l} {c}", beats=4, frames=48, fps=24)))
    run(eng, 0.1)


def make_clip(root, slug, tags):
    p = lk_lib.clip_paths(root, slug)
    p.dir.mkdir(parents=True, exist_ok=True)
    p.video.write_bytes(b"not really a video")
    p.thumbnail.write_bytes(b"not really a jpeg")
    cid = str(uuid.uuid4())
    data = lk_sc.new_sidecar(video=p.video_name, width=64, height=48, fps={"num": 24, "den": 1}, frames=48, beats=4, codec="hap",
                             tags=tags, thumbnail=p.thumbnail_name, id=cid, palette=["#112233"],
                             provenance={"program": "loopkit.ingest", "source_name": None})
    lk_sc.save(p.sidecar, data)
    return cid


def test_engine_off_at_start_and_packet_fields(env):
    pk = env.live()["showpilot"]
    assert pk["on"] is False and pk["paused_by_operator"] is False
    assert set(pk) >= {"on", "style", "phase", "next_change_in_bars", "energy", "paused_by_operator", "reason", "scene_bars",
                       "resume_after_bars", "ai", "layers"}


def test_engine_full_show_plays_scenes_without_errors_and_is_not_operator_input(env):
    fill(env)
    errs0 = len(env.live()["errors"])
    env.submit(dict(cmd="showpilot", on=True, style="flow", scene_bars=4))
    run(env, 0.1)
    assert env.live()["showpilot"]["on"] is True
    seen = set()
    for _ in range(12):                                   # 12 x 2 s = 12 bars at 120 bpm
        run(env, 2.0)
        for k, v in env.live()["transport"]["playing"].items():
            seen.add((k, tuple(v["cell"])))
    pk = env.live()["showpilot"]
    assert env.live()["errors"][errs0:] == [], env.live()["errors"]
    assert pk["paused_by_operator"] is False and pk["scenes"] >= 3
    assert len({c for _, c in seen}) >= 3                 # several columns played
    assert 0.0 < pk["energy"] <= 1.0 and pk["phase"] in ("calm", "groove", "build", "break", "drop")


def test_engine_operator_command_pauses_but_select_does_not(env):
    fill(env)
    env.submit(dict(cmd="showpilot", on=True, scene_bars=4, resume_after_bars=8))
    run(env, 3.0)
    env.submit(dict(cmd="select", layer=1))
    run(env, 1.0)
    assert env.live()["showpilot"]["paused_by_operator"] is False
    env.submit(dict(cmd="set", path="layer/0/opacity", value=0.5))
    run(env, 1.0)
    pk = env.live()["showpilot"]
    assert pk["paused_by_operator"] is True and "took the controls" in pk["reason"]
    run(env, 18.0)                                         # 9 bars without a touch
    assert env.live()["showpilot"]["paused_by_operator"] is False


def test_engine_bad_showpilot_command_is_reported(env):
    env.submit(dict(cmd="showpilot", on=True, style="loud"))
    run(env, 0.1)
    e = env.live()["errors"][-1]
    assert e["cmd"] == "showpilot" and "style" in e["error"] and env.live()["showpilot"]["on"] is False


def test_engine_full_show_is_never_saved_and_a_show_load_switches_it_off(env):
    fill(env)
    env.submit(dict(cmd="showpilot", on=True))
    env.submit(dict(cmd="show_save", name="set one"))
    run(env, 0.2)
    env.flush()
    text = (env.state_dir / "shows" / "set-one.json").read_text("utf-8")
    assert "showpilot" not in text
    env.submit(dict(cmd="show_load", name="set one"))
    for _ in range(20):
        run(env, 0.05)
        env.flush()
    assert env.live()["showpilot"]["on"] is False


def test_engine_places_library_clips_through_the_normal_path(env):
    ids = [make_clip(env.root, f"water-{i}", ["water", "calm"]) for i in range(5)]
    lib = sl.Library(env.root)
    lib.rescan()
    env.library = lib
    try:
        env.submit(dict(cmd="showpilot", on=True, scene_bars=4))
        run(env, 0.1)
        env.flush()
        run(env, 16.0)
        slots = json.loads(env.structure()[1])["comp"]["decks"][0]["slots"]
        placed = [s["clip"]["id"] for s in slots.values()]
        assert placed and set(placed) <= set(ids)
        assert env.live()["errors"] == [], env.live()["errors"]
        assert env.live()["transport"]["playing"]
        assert env.live()["showpilot"]["paused_by_operator"] is False
        assert all(i in env.clip_paths for i in placed)
    finally:
        lib.close()


def test_engine_switch_off_puts_values_back(env):
    fill(env, cols=2, layers_=1)
    env.submit(dict(cmd="showpilot", on=True, scene_bars=8, style="peak"))
    run(env, 12.0)
    env.submit(dict(cmd="showpilot", on=False))
    run(env, 0.2)
    assert env.live()["values"]["layer/0/opacity"] == 1.0
    assert env.live()["showpilot"]["on"] is False


def test_engine_ai_hook_is_non_blocking_and_its_answer_lands(env):
    fill(env)
    calls = []
    env.showpilot_ai = lambda ctx, done: calls.append((ctx, done))
    env.submit(dict(cmd="showpilot", on=True, ai=True, scene_bars=4))
    run(env, 1.0)
    assert len(calls) == 1 and "energy" in calls[0][0]
    calls[0][1]({"style": "calm", "tags": ["water"]})
    run(env, 0.1)
    assert env.live()["showpilot"]["direction"] == {"style": "calm", "tags": ["water"]}


def test_engine_ai_hook_missing_or_failing_is_harmless(env):
    fill(env)
    env.submit(dict(cmd="showpilot", on=True, ai=True, scene_bars=4))
    run(env, 4.0)
    assert env.live()["showpilot"]["on"] and env.live()["showpilot"]["direction"] is None

    def boom(ctx, done):
        raise RuntimeError("no")
    env.showpilot_ai = boom
    run(env, 20.0)
    assert env.live()["showpilot"]["on"]


# ================================================================ the assistant's rule

def test_assistant_knows_showpilot_and_switches_it_on_only_when_asked():
    from stage import assistant as sa
    assert "showpilot" in sa.COMMANDS and "RULE" in sa.COMMANDS["showpilot"]["what"]
    assert sa.check_command(dict(cmd="showpilot", on=True, style="calm", scene_bars=8)) == dict(cmd="showpilot", on=True, style="calm", scene_bars=8)
    with pytest.raises(ValueError):
        sa.check_command(dict(cmd="showpilot", on=True, style="loud"))
    with pytest.raises(ValueError):
        sa.check_command(dict(cmd="showpilot", on=True, ai=True))          # the AI never switches its own direction on
    assert sa.asks_for_showpilot("play the full show for me") and sa.asks_for_showpilot("start the show pilot")
    assert sa.asks_for_showpilot("Full-show, calm please")
    assert not sa.asks_for_showpilot("change scenes every 8 bars") and not sa.asks_for_showpilot("switch the autopilot on")


def test_assistant_answer_with_showpilot_on_is_rejected_unless_requested(tmp_path):
    import time
    from stage import assistant as sa
    from stage import assistant_backends as sb
    t = [1000.0]
    eng = se.Engine(tmp_path / "lib", tmp_path / "state", clock=Clock(now=lambda: t[0]), now=lambda: t[0])
    try:
        ans = json.dumps(dict(mode="suggest", say="ok", steps=[], commands=[dict(cmd="showpilot", on=True)], highlight=[]))
        b = sb.FakeBackend([ans, ans])
        a = sa.Assistant(eng, None, b, now=lambda: t[0], poll=False)
        a.set_settings(enabled=True, backend=b.name)
        results = []
        for text in ("make it nice", "run the full show"):
            i = a.ask(text)
            end = time.time() + 5
            while time.time() < end:
                e = next(x for x in a.state()["conversation"] if x["id"] == i)
                if e["status"] != "thinking":
                    break
                time.sleep(0.01)
            results.append(e["commands"][0]["status"])
        assert results == ["rejected", "pending"]
    finally:
        eng.close()


def test_assistant_direction_hook_with_a_fake_backend(tmp_path):
    import threading
    from stage import assistant as sa
    from stage import assistant_backends as sb
    t = [1000.0]
    eng = se.Engine(tmp_path / "lib", tmp_path / "state", clock=Clock(now=lambda: t[0]), now=lambda: t[0])
    try:
        b = sb.FakeBackend(['{"style": "peak", "mood": ["hot"], "tags": ["fire", "neon"]}'])
        a = sa.Assistant(eng, None, b, now=lambda: t[0], poll=False)
        assert eng.showpilot_ai is not None                # the assistant offers itself as the Full show's AI
        got, ev = [], threading.Event()
        a.direction(dict(style="flow", energy=0.5), lambda d: (got.append(d), ev.set()))
        assert ev.wait(5) and got == [None]                # off: answers None at once
        a.set_settings(enabled=True, backend=b.name)
        got.clear()
        ev.clear()
        a.direction(dict(style="flow", energy=0.5, playing_tags=["water"]), lambda d: (got.append(d), ev.set()))
        assert ev.wait(5) and got[0] == {"style": "peak", "mood": ["hot"], "tags": ["fire", "neon"]}
        assert "full show" in b.prompts[-1].lower() and "water" in b.prompts[-1]
    finally:
        eng.close()


def test_the_pilots_small_moves_never_fill_the_operators_undo_history(env):
    fill(env)
    env.submit(dict(cmd="set", path="layer/0/opacity", value=0.9))   # the operator's own edit: one undo step
    run(env, 0.1)
    undo0 = len(env.comp._undo)
    env.submit(dict(cmd="showpilot", on=True, style="flow", scene_bars=4))
    run(env, 0.1)
    sets = []
    orig = env.comp.apply

    def spy(c, *a, **k):
        if isinstance(c, dict) and c.get("cmd") == "set":
            sets.append((c, k.get("undo", True)))
        return orig(c, *a, **k)
    env.comp.apply = spy
    run(env, 16.0)                                        # 8 bars of breathing
    env.comp.apply = orig
    pilot_sets = [c for c, undo in sets if undo is False]
    assert pilot_sets, "the pilot made no small moves to check"
    assert all(undo is False for _, undo in sets)          # every set in that stretch came from the pilot, none recorded
    # undo now takes back the operator's own edit, not a pilot move
    env.submit(dict(cmd="showpilot", on=False))
    run(env, 0.1)
    assert len(env.comp._undo) == undo0                    # a full grid: it placed no clips, and its small moves record nothing


def test_model_apply_without_undo_leaves_history_and_redo_alone():
    from stage import model as md
    c = md.Composition.new(layers=2, columns=2)
    c.apply(dict(cmd="set", path="layer/0/opacity", value=0.5))
    c.undo()
    n_undo, n_redo = len(c._undo), len(c._redo)
    c.apply(dict(cmd="set", path="layer/1/opacity", value=0.7), undo=False)
    assert len(c._undo) == n_undo and len(c._redo) == n_redo       # a pilot move neither records nor drops the redo
    assert c.layers[1].bank.base("opacity") == 0.7
