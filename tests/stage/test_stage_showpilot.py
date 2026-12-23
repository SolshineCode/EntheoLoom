"""stage.showpilot: the Full show autopilot. Energy model, scene choice, bar-grid timing, operator hand-back, safety, the
engine command and live packet, and every emitted command run through the real engine. No AI service is ever called."""
import collections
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


# ================================================================ vocals and the room (hints from stage.voice / stage.roomsense)

def sung(beat, level=0.8, on=1.0):
    return dict(level=level, kick_n=float(math.floor(beat) + 1), voice_on=on, voice=0.9 * on)


def test_vocal_flag_follows_the_voice_gate_with_a_little_memory_and_is_in_the_packet():
    s = Sim(pilot(scene_bars=8), state(PREPARED, playing={"0": 0, "1": 0}))
    s.run(1)
    assert s.p.vocal is False and s.p.packet()["vocal"] is False          # no voice keys at all (an older analyzer)
    s.run(0.25, audio=sung)                                               # one sung beat is not yet "vocals"
    assert s.p.vocal is False
    s.run(0.5, audio=sung)
    assert s.p.vocal is True and s.p.packet()["vocal"] is True
    s.run(0.5, audio=loud)                                                # a two-beat breath: still vocals
    assert s.p.vocal is True
    s.run(1, audio=loud)
    assert s.p.vocal is False
    s.run(1, audio=lambda b: sung(b, on=1.0 if (b * 8) % 8 < 3 else 0.0)) # the gate open for under half of each beat
    assert s.p.vocal is False
    s.p.configure(dict(cmd="showpilot", on=False))
    assert s.p.packet()["vocal"] is False


def test_vocals_make_scene_changes_calmer_and_less_busy():
    cells = [(l, 0, f"clip-{l}", "flow") for l in range(4)]              # one column: the pilot composes from single cells

    def run(audio):
        s = Sim(pilot(scene_bars=4, style="peak", layers=[0, 1, 2, 3], seed=3), state(cells, playing={"0": 0}))
        s.run(4, audio=audio)
        return s
    plain, vocal = run(loud), run(sung)
    assert len(plain.scenes()[0][1]) == 3 and len(vocal.scenes()[0][1]) == 2        # one layer fewer under a singer
    assert "vocals" in vocal.p.reason and "vocals" not in plain.p.reason
    calm = [(0, c, f"calm{c}", "calm water slow") for c in range(3)]
    wild = [(0, c, f"wild{c}", "fire strobe neon") for c in range(3, 6)]
    picks = {}
    for name, audio in (("plain", lambda b: sung(b, 0.45, 0.0)), ("vocal", lambda b: sung(b, 0.45, 1.0))):
        picks[name] = 0
        for seed in range(40):
            s = Sim(pilot(scene_bars=4, style="flow", seed=seed), state(calm + wild, playing={"0": 0}))
            s.run(4, audio=audio)
            picks[name] += column(s.scenes()[0]) < 3
    assert picks["vocal"] > picks["plain"], picks                                    # the calm clips win more often


def test_a_drop_is_not_softened_by_vocals():
    s = Sim(pilot(scene_bars=16, style="peak", layers=[0, 1, 2, 3]), state([(l, 0, f"clip-{l}", "flow") for l in range(4)],
                                                                         playing={"0": 0}))
    s.p.vocal, s.p.energy.energy = True, 0.9
    out = s.p._scene(s.st, True)
    assert len([c for c in out if c["cmd"] in ("cue_only", "cue_cell")]) == 4 and "vocals" not in s.p.reason


def test_crowd_energy_is_blended_with_a_small_weight_only_while_a_camera_runs():
    def energy(extra):
        p = pilot()
        s = Sim(p, state(PREPARED, playing={"0": 0, "1": 0}))
        s.run(6, audio=lambda b: dict(dict(level=0.3, kick_n=0.0), **extra))
        return p.energy.energy
    base = energy({})
    assert energy({"room_on": 0.0, "room.crowd": 1.0}) == base            # no camera: the crowd number is ignored
    assert energy({"room.crowd": 1.0}) == base
    lively = energy({"room_on": 1.0, "room.crowd": 1.0})
    still = energy({"room_on": 1.0, "room.crowd": 0.0})
    assert lively == pytest.approx(base + 0.65 * sp.CROWD_WEIGHT * (1.0 - 0.3), abs=0.01)
    assert still == pytest.approx(base - 0.65 * sp.CROWD_WEIGHT * 0.3, abs=0.01)
    assert 0.0 < sp.CROWD_WEIGHT <= 0.25 and energy({"room_on": 1.0, "room.crowd": float("nan")}) == still


def test_runs_with_vocals_and_a_room_are_repeatable():
    def run():
        s = Sim(pilot(scene_bars=4, seed=5), state(PREPARED, playing={"0": 0, "1": 0}))
        s.run(16, audio=lambda b: dict(sung(b, on=1.0 if (b // 8) % 2 else 0.0), **{"room_on": 1.0, "room.crowd": 0.5}))
        return s.log
    assert run() == run()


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


def test_engine_recording_start_and_stop_do_not_pause_the_full_show(env):
    fill(env)
    got = []
    env.recorder_command = got.append
    env.submit(dict(cmd="showpilot", on=True, scene_bars=4, resume_after_bars=0))
    run(env, 3.0)
    ops = env.live()["operator_commands"]
    env.submit(dict(cmd="rec", op="start"))
    run(env, 1.0)
    env.submit(dict(cmd="rec", op="stop"))
    run(env, 1.0)
    assert [c["op"] for c in got] == ["start", "stop"]
    assert env.live()["showpilot"]["paused_by_operator"] is False
    assert env.live()["operator_commands"] == ops + 2          # the live packet's counter is unchanged in meaning
    assert "rec" in se.PILOT_NOT_OPERATOR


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


# ================================================================ scenes nobody could see, and silence (the overnight run of 2026-12-09)

def lay(**kw):
    return dict(dict(fx=False, ignore=False, opacity=1.0, effects=[]), **kw)


DARK_LAYER = dict(opacity=0.0, opacity_max=0.0)                           # can never show (0 x a scale driver, or bypassed)
ACCENT = dict(opacity=0.0, opacity_max=1.0, opens_with=["low"])           # dark until the bass opens it
# columns 0..3: 0, 1 and 3 have clips on the two normal layers; column 2 has one clip, on layer 2 only
THREE_PLUS_ONE = [(l, c, f"clip-{l}-{c}", f"Clip {l} {c}") for c in (0, 1, 3) for l in (0, 1)] + [(2, 2, "lonely", "Lonely")]


def chill(beat):
    """A quiet intro: soft pads with some bass, no kick."""
    return dict(level=0.15, low=0.5, kick_n=0.0, silence=0.0)


def chill_no_bass(beat):
    return dict(level=0.15, low=0.0, kick_n=0.0, silence=0.0)


def silent(beat):
    return dict(level=0.0, low=0.0, kick_n=0.0, silence=1.0)


def test_a_column_whose_only_clip_is_on_a_layer_that_cannot_show_is_never_chosen():
    for extra in (DARK_LAYER, dict(hidden=True)):
        lays = [lay(), lay(), lay(**extra)]
        s = Sim(pilot(scene_bars=4), state(THREE_PLUS_ONE, lays=lays, playing={"0": 0, "1": 0}))
        s.run(96)
        cols = [column(x) for x in s.scenes()]
        assert len(cols) >= 20 and 2 not in cols and {0, 1, 3} <= set(cols), cols


def test_a_sound_opened_layer_alone_is_for_quiet_music_only():
    lays = [lay(), lay(), lay(**ACCENT)]
    s = Sim(pilot(scene_bars=4), state(THREE_PLUS_ONE, lays=lays, playing={"0": 0, "1": 0}))
    s.run(96)                                                             # loud, kick on every beat
    assert 2 not in [column(x) for x in s.scenes()]
    n = len(s.scenes())
    s.run(96, audio=chill)                                                # a chill part with bass: now it is welcome
    later = [column(x) for x in s.scenes()[n + 2:]]
    assert 2 in later and len(set(later)) >= 3, later                     # used, and not the only thing shown
    s2 = Sim(pilot(scene_bars=4), state(THREE_PLUS_ONE, lays=lays, playing={"0": 0, "1": 0}))
    s2.run(96, audio=chill_no_bass)                                       # quiet, but nothing would open the layer
    assert 2 not in [column(x) for x in s2.scenes()]


def test_a_drop_never_lands_on_a_sound_opened_layer_alone():
    lays = [lay(), lay(), lay(**ACCENT)]
    for seed in range(6):
        s = Sim(pilot(scene_bars=8, seed=seed), state(THREE_PLUS_ONE, lays=lays, playing={"0": 0, "1": 0}))
        s.run(12, audio=chill)
        s.run(12)                                                         # the kick comes in: a drop
        drops = [cmds for b, cmds in s.log if any(c["cmd"] == "go" for c in cmds) and b >= 48]
        assert drops
        assert all(not any(c["cmd"] == "cue_column" and c["column"] == 2 for c in cmds) for cmds in drops)


def test_when_nothing_would_show_it_says_so_and_launches_nothing():
    lays = [lay(**DARK_LAYER), lay(hidden=True)]
    s = Sim(pilot(scene_bars=4), state(PREPARED, lays=lays))
    s.run(12)
    assert not s.gos()
    assert "would show" in s.p.reason and s.p.packet()["scenes"] == 0


def test_in_silence_scenes_change_slowly_and_it_says_so():
    s = Sim(pilot(scene_bars=4), state(PREPARED, playing={"0": 0, "1": 0}))
    s.run(16)
    n = len(s.scenes())
    assert n >= 3 and s.p.packet()["quiet"] is False
    s.run(4, audio=silent)                                                # the first silent bars: nothing is decided yet
    s.run(64, audio=silent)
    quiet_scenes = len(s.scenes()) - n
    assert 1 <= quiet_scenes <= 6, quiet_scenes                          # 64 bars at 4 bars a scene would be 16
    pk = s.p.packet()
    assert pk["quiet"] is True and "no sound" in pk["reason"].lower()
    k = len(s.scenes())
    s.run(3)                                                              # the music is back: a scene within two bars
    assert len(s.scenes()) > k and s.p.packet()["quiet"] is False


def test_in_silence_a_sound_opened_layer_alone_is_not_chosen():
    lays = [lay(), lay(), lay(**ACCENT)]
    s = Sim(pilot(scene_bars=4), state(THREE_PLUS_ONE, lays=lays, playing={"0": 0, "1": 0}))
    s.run(8, audio=chill)
    n = len(s.scenes())
    s.run(200, audio=silent)
    assert 2 not in [column(x) for x in s.scenes()[n + 1:]]


def test_engine_tells_the_pilot_which_layers_can_show(env):
    eng = env
    fill(eng, cols=2, layers_=4)
    eng.submit(dict(cmd="set", path="layer/1/opacity", value=0.0))
    eng.submit(dict(cmd="driver_add", path="layer/1/opacity", spec=dict(kind="audio", source="low", mode="scale", depth=1.0)))
    eng.submit(dict(cmd="set", path="layer/2/opacity", value=0.0))
    eng.submit(dict(cmd="driver_add", path="layer/2/opacity", spec=dict(kind="audio", source="low", mode="add", amount=0.8)))
    eng.submit(dict(cmd="layer_set", layer=3, bypass=True))
    run(eng, 0.2)
    assert eng.live()["errors"] == [], eng.live()["errors"]
    ls = eng._showpilot_state()["layers"]
    assert ls[0]["hidden"] is False and ls[0]["opacity_max"] > 0.5 and ls[0]["opens_with"] == []
    assert ls[1]["opacity_max"] == 0.0                                    # 0 times anything is 0: it can never show
    assert ls[2]["opacity"] == 0.0 and ls[2]["opacity_max"] >= 0.79 and ls[2]["opens_with"] == ["low"]
    assert ls[3]["hidden"] is True
    eng.submit(dict(cmd="layer_set", layer=3, bypass=False))
    eng.submit(dict(cmd="layer_set", layer=0, solo=True))
    run(eng, 0.2)
    ls = eng._showpilot_state()["layers"]
    assert ls[0]["hidden"] is False and ls[3]["hidden"] is True          # soloed out
    eng.submit(dict(cmd="layer_set", layer=0, solo=False))
    eng.submit(dict(cmd="layer_set", layer=0, side="a"))
    eng.submit(dict(cmd="set", path="comp/crossfade", value=1.0))
    run(eng, 0.2)
    ls = eng._showpilot_state()["layers"]
    assert ls[0]["hidden"] is True and ls[3]["hidden"] is False          # side A with the crossfader at B


# ================================================================ review 2026-12-10: the clock, homes, hand-back, drops

def test_a_beat_that_jumps_backwards_replans_scenes_and_breathing_within_a_bar():
    s = Sim(pilot(scene_bars=4, style="peak"), state(PREPARED))
    s.run(40)
    gos, sets = len(s.gos()), sum(1 for c in all_cmds(s) if c["cmd"] == "set")
    s.k = 0                                                # a clock resync, MIDI Start or Link join: beat 0 again
    s.run(1)
    assert s.p.packet()["next_change_in_bars"] <= 4
    s.run(8)
    assert len(s.gos()) - gos >= 2                         # scenes again, on the new time line
    assert sum(1 for c in all_cmds(s) if c["cmd"] == "set") > sets      # and it breathes again


def test_a_beat_that_jumps_backwards_restarts_the_quiet_count_of_a_pause():
    s = Sim(pilot(scene_bars=4, resume_after_bars=8), state(PREPARED))
    s.run(40)
    s.ops += 1
    s.run(1)
    assert s.p.paused
    s.k = 0
    s.run(7)
    assert s.p.paused
    s.run(3)
    assert not s.p.paused                                  # 8 bars on the new time line, not 40


def test_pause_and_resume_never_ratchet_the_breathing_values_down():
    lays = layers(1)
    lays[0]["effects"] = [dict(kind="glow", enabled=True, mix=1.0)]
    s = Sim(pilot(scene_bars=8, style="peak", resume_after_bars=8), state([(0, 0, "a", "a"), (0, 1, "b", "b")], lays=lays, n=1))
    for _ in range(10):
        s.run(16)
        s.ops += 1                                         # a touch on something else: pause, then it resumes by itself
        s.run(9)
    for c in all_cmds(s):
        if c["cmd"] == "set":                              # always within the depth below the real home (1.0)
            assert c["value"] >= (0.75 if c["path"].endswith("opacity") else 0.7) - 1e-9, c
    s.apply(s.p.configure(dict(cmd="showpilot", on=False), s.st))
    assert s.st["layers"][0]["opacity"] == 1.0 and s.st["layers"][0]["effects"][0]["mix"] == 1.0


def breathing_down():
    s = Sim(pilot(scene_bars=8, style="peak"), state([(0, 0, "a", "a"), (0, 1, "b", "b")], n=1))
    for _ in range(64):
        s.run(1)
        if s.st["layers"][0]["opacity"] < 0.99:
            return s
    raise AssertionError("the pilot never moved the opacity")


def test_switching_off_while_paused_puts_back_what_is_still_the_pilots():
    s = breathing_down()
    s.ops += 1
    s.run(1)
    assert s.p.paused and s.st["layers"][0]["opacity"] < 0.99          # a pause sends nothing: the value stays
    assert s.p.held(s.st) == [("layer/0/opacity", 1.0)]
    assert s.p.configure(dict(cmd="showpilot", on=False), s.st) == [dict(cmd="set", path="layer/0/opacity", value=1.0, g="showpilot")]


def test_a_value_the_operator_moved_is_theirs_and_is_never_put_back():
    s = breathing_down()
    s.ops += 1
    s.st["layers"][0]["opacity"] = 0.5                    # the operator's own fader move
    s.run(1)
    assert s.p.held(s.st) == []
    assert s.p.configure(dict(cmd="showpilot", on=False), s.st) == []


def test_a_value_changed_under_the_pilot_becomes_the_new_home():
    s = breathing_down()
    n = len(s.log)
    s.st["layers"][0]["opacity"] = 0.7                    # the assistant set it: not an operator command, no pause
    s.run(24)
    vals = [c["value"] for _, cmds in s.log[n:] for c in cmds if c["cmd"] == "set"]
    assert vals and all(sp.OPACITY_FLOOR <= v <= 0.7 for v in vals)
    assert abs(vals[0] - 0.7) <= sp.STEP["peak"] + 1e-9   # it carries on from the real value, not from its memory
    back = s.p.configure(dict(cmd="showpilot", on=False), s.st)
    assert back in ([], [dict(cmd="set", path="layer/0/opacity", value=0.7, g="showpilot")])


def test_a_removed_layer_never_moves_the_pilots_memory_onto_its_neighbour():
    lays = [dict(fx=False, ignore=False, opacity=1.0, effects=[], uid=10), dict(fx=False, ignore=False, opacity=0.65, effects=[], uid=11)]
    cells = [(l, c, f"c{l}{c}", "x") for l in range(2) for c in range(3)]
    s = Sim(pilot(scene_bars=8, style="peak"), state(cells, lays=lays, n=2))
    for _ in range(64):
        s.run(1)
        if s.st["layers"][0]["opacity"] < 0.99 and "1" in s.st["playing"]:
            break
    assert s.st["layers"][0]["opacity"] < 0.99
    was = s.st["layers"][1]["opacity"]
    # the assistant removes the top layer (not an operator command): layer uid 11 is index 0 now
    s.st["layers"].pop(0)
    s.st["cells"] = [[0, c[1], c[2], c[3]] for c in s.st["cells"] if c[0] == 1]
    s.st["playing"] = {"0": s.st["playing"]["1"]}
    n = len(s.log)
    s.run(6)
    sets = [c for _, cmds in s.log[n:] for c in cmds if c["cmd"] == "set"]
    assert sets and all(c["path"] == "layer/0/opacity" and sp.OPACITY_FLOOR <= c["value"] <= 0.65 for c in sets), sets
    assert abs(sets[0]["value"] - was) <= sp.STEP["peak"] + 1e-9
    back = s.p.configure(dict(cmd="showpilot", on=False), s.st)
    assert back in ([], [dict(cmd="set", path="layer/0/opacity", value=0.65, g="showpilot")])


def test_a_setting_change_while_paused_does_not_hand_back_but_hand_back_does():
    s = Sim(pilot(scene_bars=4, resume_after_bars=0), state(PREPARED))
    s.run(2)
    s.ops += 1
    s.run(1)
    assert s.p.paused
    whole = dict(cmd="showpilot", on=True, style="calm", scene_bars=8, resume_after_bars=0, ai=False)   # what the panel sends for Style
    s.p.configure(whole)
    assert s.p.paused and s.p.style == "calm" and s.p.packet()["paused_by_operator"]
    s.run(8)
    assert s.p.paused and len(s.gos()) == 1
    s.p.configure(dict(whole, resume=True))                # the panel's Hand back
    assert not s.p.paused
    with pytest.raises(ValueError):
        s.p.configure(dict(cmd="showpilot", on=True, resume="yes"))


def test_one_stray_kick_after_kick_free_bars_is_not_a_drop():
    m = sp.EnergyModel()
    drops = [m.feed_beat(0.12, 1 if k % 12 == 0 else 0)["drop"] for k in range(128)]
    assert not any(drops)


def test_kicks_that_really_come_back_at_the_same_level_are_a_drop_within_the_bar():
    m = sp.EnergyModel()
    feed(m, 16, 0.5, 1)
    feed(m, 12, 0.5, 0)
    assert any(m.feed_beat(0.5, 1)["drop"] for _ in range(4))


def test_quiet_music_with_stray_kicks_keeps_calm_on_its_grid_without_cuts():
    s = Sim(pilot(scene_bars=32, style="calm"), state(PREPARED, playing={"0": 0, "1": 0}))
    s.run(128, audio=lambda b: dict(level=0.12, kick_n=float(math.floor(b / 12))))
    assert len(s.gos()) <= 4 and all(c["transition"]["kind"] == "fade" for _, c in s.gos())


def test_calm_keeps_a_fade_on_a_drop():
    s = Sim(pilot(scene_bars=32, style="calm"), state(PREPARED, playing={"0": 0, "1": 0}))

    def music(b):
        br = math.floor(b / 4)
        kick = not (6 <= br < 9)
        return dict(level=0.7 if kick else 0.4, kick_n=float(math.floor(b) + 1 if kick else 25))
    s.run(12, audio=music)
    beat, c = s.gos()[0]
    assert 36 <= beat < 40 and c["transition"]["kind"] == "fade" and s.p.reason.startswith("drop")


def test_with_one_usable_clip_it_is_not_restarted_every_phrase():
    s = Sim(pilot(scene_bars=4), state([(0, 0, "a", "a")], n=1))
    s.run(21)
    assert len(s.gos()) == 1 and s.p.packet()["scenes"] == 1
    assert "already plays" in s.p.reason
    s.st["playing"] = {}                                   # something stopped it: the next line brings it back
    s.run(5)
    assert len(s.gos()) == 2


def test_no_prepared_column_is_starved_for_a_whole_set():
    tags = [["fire", "neon"], ["strobe", "laser"], ["rave", "techno"], ["glitch", "fast"], ["party", "bright"],
            ["calm", "water"], ["slow", "mist"], ["ocean", "soft"], ["dream", "clouds"], ["forest", "night"]]
    lib = [dict(id=f"k{c}", tags=tags[c], palette=["#336699"], name=f"k{c}") for c in range(10)]
    cells = [(0, c, f"k{c}", f"k{c}") for c in range(10)]
    s = Sim(pilot(scene_bars=4, style="peak"), state(cells, n=1, columns=10, library=lib))
    s.run(4 * 200)
    plays = collections.Counter(k[1] for k in s.scenes())
    assert set(plays) == set(range(10)), plays
    assert sum(plays[c] for c in range(5)) > sum(plays[c] for c in range(5, 10))      # the fit still decides most of the time


# ---- the same through the engine

def test_engine_a_resync_that_is_not_the_operators_never_freezes_the_full_show(env):
    fill(env)
    env.submit(dict(cmd="showpilot", on=True, style="peak", scene_bars=4))
    run(env, 24.0)                                         # 12 bars
    n = env.live()["showpilot"]["scenes"]
    env.submit(dict(cmd="resync"), source="assistant")     # as MIDI Start or a Link join: beat 0, no pause
    run(env, 0.5)
    pk = env.live()["showpilot"]
    assert pk["paused_by_operator"] is False and pk["next_change_in_bars"] <= 4
    run(env, 16.0)
    assert env.live()["showpilot"]["scenes"] >= n + 2


def test_engine_breathing_is_never_what_a_save_or_the_autosave_holds_and_never_makes_the_show_dirty(env):
    fill(env, cols=2, layers_=1)
    env.submit(dict(cmd="show_save", name="clean"))
    run(env, 0.2)
    env.submit(dict(cmd="showpilot", on=True, scene_bars=8, style="peak"))
    for _ in range(40):
        run(env, 1.0)
        if env.live()["values"]["layer/0/opacity"] < 0.99:
            break
    assert env.live()["values"]["layer/0/opacity"] < 0.99
    assert env.live()["show"]["dirty"] is False            # its small moves are not edits of the show
    env._autosave()
    env.submit(dict(cmd="show_save", name="mid breath"))   # Save pauses it; the file must hold the real value
    run(env, 0.2)
    env.flush()
    for f in (env.state_dir / "shows" / "mid-breath.json", env.state_dir / "autosave.json"):
        assert json.loads(f.read_text("utf-8"))["layers"][0]["params"]["opacity"]["base"] == 1.0, f.name
    assert env.live()["showpilot"]["paused_by_operator"] is True
    env.submit(dict(cmd="showpilot", on=False))           # off while paused: what is still its own goes home
    run(env, 0.2)
    assert env.live()["values"]["layer/0/opacity"] == 1.0 and env.live()["show"]["dirty"] is False


def test_engine_state_names_layers_and_effects_by_identity(env):
    fill(env)
    env.submit(dict(cmd="fx_add", target="layer/1", type="blur"))
    run(env, 0.1)
    st = env._showpilot_state()
    assert [l["uid"] for l in st["layers"]] == [l.uid for l in env.comp.layers]
    assert st["layers"][1]["effects"][0]["key"] == id(env.comp.layers[1].effects[0])


def test_engine_midi_copilot_and_rec_buttons_do_not_pause_the_full_show(env):
    n = env._pilot_ops
    for name in ("copilot_skip", "copilot_next", "select"):
        env._midi_emit(dict(cmd=name))
    assert env._pilot_ops == n
    env._midi_emit(dict(cmd="set", path="layer/0/opacity", value=0.9))
    assert env._pilot_ops == n + 1


def test_engine_the_full_show_is_not_the_operators_hand_on_the_timeline(env):
    fill(env)
    env.submit(dict(cmd="tl_play"))
    run(env, 0.2)
    assert env.player.playing
    touched = []
    env.player.touched = lambda path, layer=None: touched.append(path)
    env.submit(dict(cmd="showpilot", on=True, scene_bars=4, style="peak"))
    run(env, 16.0)
    assert env.live()["showpilot"]["scenes"] >= 2 and env.live()["showpilot"]["paused_by_operator"] is False
    assert touched == [] and env._tl_hand == set()        # its launches and small moves take no lane from the automation
    env.submit(dict(cmd="set", path="layer/0/opacity", value=0.9))      # the operator's own hand still does
    run(env, 0.1)
    assert touched == ["layer/0/opacity"]


# ================================================================ busy tracks: scenes get time to be seen

def _kick_gaps(gaps):
    """Music with kicks except in the given bars [(first, last_exclusive), ...]; the kicks come back loud after each."""
    def music(b):
        br = math.floor(b / 4)
        kick = not any(a <= br < z for a, z in gaps)
        return dict(level=0.7 if kick else 0.4, kick_n=float(math.floor(b) + 1 if kick else 0))
    return music


def _scene_bars_of(s):
    return [math.floor(b / 4) + 1 for b, _ in s.gos()]          # the bar each scene lands on


def test_a_drop_does_not_cut_a_scene_that_has_only_just_come():
    """A regular change lands on bar 8; the kicks come back in bar 9. The new scene is one bar old: it stays."""
    s = Sim(pilot(scene_bars=8, style="flow"), state(PREPARED, playing={"0": 0, "1": 0}))
    s.run(14, audio=_kick_gaps([(6, 9)]))
    bars = _scene_bars_of(s)
    assert 8 in bars, bars
    assert not any(8 < b < 12 for b in bars), bars


def test_after_a_drop_the_next_regular_change_waits_a_whole_interval():
    """16-bar scenes. A drop change lands around bar 22; the grid's next line is 32, ten bars on: too soon after a
    drop, so the next regular change is 48."""
    s = Sim(pilot(scene_bars=16, style="flow"), state(PREPARED, playing={"0": 0, "1": 0}))
    s.run(40, audio=_kick_gaps([(19, 21)]))
    bars = _scene_bars_of(s)
    drop = [b for b in bars if 20 < b < 24]
    assert drop, bars
    assert not any(drop[0] < b < drop[0] + 16 for b in bars), bars


def test_drops_are_at_least_eight_bars_apart():
    m = sp.EnergyModel()
    assert m.COOLDOWN == 32
    drops = []
    for beat in range(4 * 40):
        br = beat // 4
        kick = not (br % 5 in (2, 3))                      # a two-bar kick gap every five bars, as in a busy fill-heavy track
        if m.feed_beat(0.7 if kick else 0.4, 1 if kick else 0)["drop"]:
            drops.append(beat)
    assert drops and all(b - a >= 32 for a, b in zip(drops, drops[1:])), drops


def test_loops_that_turn_up_a_moment_later_are_played_on_the_next_bar_not_a_scene_later():
    """The library is read in the background when the Full show is switched on: on an empty grid the first look finds
    nothing. A new installation then showed black for up to a minute."""
    p = sp.ShowPilot(seed=1)
    p.configure(dict(on=True))
    st = state(library=[])
    s = Sim(p, st).run(1, audio=quiet)
    assert not s.gos() and "nothing to play" in p.reason
    st["library"] = [lib_rec(i, ["calm"]) for i in range(3)]
    s.run(3, audio=quiet)
    assert any(c["cmd"] == "slot_from_library" for _b, cmds in s.log for c in cmds) and s.gos(), p.reason
