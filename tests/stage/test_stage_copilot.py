"""stage.copilot: proposals in PREVIEW. Timing on the phrase grid, never clobbering a cue it did not make, expiry and
withdrawal, GO takes it, skip / next idea, adapting to what is ignored, the AI source with a fake hook, and that it never
touches LIVE, master or BLACKOUT. Headless engine, no GL, no AI service."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import copilot as cp  # noqa: E402
from stage import engine as se  # noqa: E402
from stage.clock import Clock  # noqa: E402

FEATURE_KEYS = ["level", "low", "mid", "high", "flux", "silence", "stale", "kick", "snare", "hat", "onset",
                "kick_n", "snare_n", "hat_n", "onset_n"] + [f"band{i}" for i in range(8)]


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
    eng.now, eng.an = now, an
    eng.applied = []
    real = eng._copilot_apply

    def spy(cmds):
        eng.applied += [dict(c) for c in cmds]
        return real(cmds)
    eng._copilot_apply = spy
    yield eng
    eng.close()


def run(eng, seconds, dt=1 / 30, watch=None):
    for _ in range(int(round(seconds / dt))):
        eng.now.t += dt
        eng.an.f["level"] = 0.6
        eng.an.f["kick_n"] = float(math.floor(eng.clock.state().beat))
        eng.frame(dt)
        if watch is not None:
            watch(eng)


def fill(eng, cols=4, layers_=2):
    for l in range(layers_):
        for c in range(cols):
            eng.submit(dict(cmd="slot_set", deck=0, layer=l, column=c, clip=dict(id=f"c{l}{c}", name=f"C {l} {c}", beats=4, frames=48, fps=24)))
    run(eng, 0.1)


def pk(eng):
    return eng.live()["copilot"]


def cued(eng):
    t = eng.live()["transport"]
    return t["cued"], t["cued_stops"]


def bar(eng):
    return int(math.floor(eng.clock.state().beat / 4 + 1e-9))


def start(eng, **cfg):
    eng.submit(dict(dict(cmd="copilot", on=True, every_bars=4, source="pilot", expire_bars=4), **cfg))
    run(eng, 0.05)


# ================================================================ pure

@pytest.mark.parametrize("bad", [dict(), dict(on=1), dict(on=True, every_bars=5), dict(on=True, source="robot"),
                                 dict(on=True, expire_bars=3), dict(on=True, every_bars=True), dict(on=True, colour="red")])
def test_config_is_checked(bad):
    c = cp.CoPilot()
    with pytest.raises(ValueError):
        c.configure(dict(bad, cmd="copilot"))
    assert c.on is False


def test_fingerprint_and_withdraw_only_uncue():
    fp = cp.fingerprint(dict(cued={"0": [0, 2], "1": [0, 2]}, cued_stops=[3]))
    assert fp == (((0, (0, 2)), (1, (0, 2))), (3,))
    assert cp.fingerprint({}) == cp.EMPTY
    assert cp.withdraw_cmds(fp) == [dict(cmd="uncue", layer=0), dict(cmd="uncue", layer=1), dict(cmd="uncue", layer=3)]


def test_clean_pick():
    assert cp.clean_pick({"pick": 2, "why": "  warm\n colours "}, 4) == (1, "warm colours")
    assert cp.clean_pick({"pick": "3"}, 4) == (2, "")
    for bad in (None, {}, {"pick": 0}, {"pick": 5}, {"pick": True}, {"pick": 1.5}):
        assert cp.clean_pick(bad, 4) is None


# ================================================================ engine

def test_off_at_start_and_packet_fields(env):
    p = pk(env)
    assert p["on"] is False and p["proposal"] is None
    assert set(p) >= {"on", "every_bars", "source", "expire_bars", "effective_every_bars", "proposal", "thinking", "next_in_bars",
                      "taken", "skipped", "expired", "edited", "nexts", "ignored", "note"}


def test_first_idea_on_the_next_bar_then_in_the_last_bar_before_each_phrase_line(env):
    fill(env)
    start(env, expire_bars=4)
    made = []

    def watch(e):
        p = pk(e)["proposal"]
        if p and (not made or made[-1][1] != p["id"]):
            made.append((bar(e), p["id"]))
    run(env, 26.0, watch=watch)                           # 13 bars at 120 bpm
    assert len(made) >= 3
    assert all(b % 4 == 3 for b, _ in made[1:]), made     # in the last bar of a 4-bar phrase
    p = pk(env)["proposal"]
    assert p["state"] == "cued" and p["label"] and p["why"] and p["made_by"] == "pilot"
    assert cued(env) != ({}, [])                          # it shows in PREVIEW like a hand cue


def test_never_launches_never_master_blackout_and_not_operator_input(env):
    fill(env)
    ops = env.live()["operator_commands"]
    master = env.live()["values"].get("comp/master")
    start(env, expire_bars=2)
    ops += 1                                              # the copilot command itself came from the operator
    run(env, 30.0)
    assert env.live()["transport"]["playing"] == {}       # nothing went LIVE by itself
    assert env.live()["transport"]["pending"] is None
    assert {c["cmd"] for c in env.applied} <= cp.EMITS and env.applied
    assert env.live()["values"].get("comp/master") == master and env.live()["safety"]["blackout"] is False
    assert env.live()["operator_commands"] == ops
    assert [e for e in env.live()["errors"] if e["cmd"] == "copilot"] == []


def test_go_takes_the_idea(env):
    fill(env)
    start(env)
    run(env, 2.5)
    p = pk(env)["proposal"]
    assert p and p["state"] == "cued"
    env.submit(dict(cmd="go", unit="now"))
    run(env, 0.2)
    c = pk(env)
    assert c["taken"] == 1 and c["proposal"] is None and c["note"].startswith("taken")
    playing = {int(k): tuple(v["cell"]) for k, v in env.live()["transport"]["playing"].items()}
    assert {l: (0, col) for l, col in p["cells"]} == playing


def test_a_human_cue_is_never_overwritten_the_idea_is_a_ghost_and_waits(env):
    fill(env)
    env.submit(dict(cmd="cue_cell", deck=0, layer=1, column=3))
    start(env, expire_bars=8)
    run(env, 2.5)
    p = pk(env)["proposal"]
    assert p and p["state"] == "ghost"
    assert cued(env) == ({"1": [0, 3]}, [])               # the operator's cue is untouched
    assert all(c["cmd"] != "uncue" for c in env.applied) and env.applied == []
    env.submit(dict(cmd="cancel"))                        # the operator clears their cue: the idea comes into PREVIEW
    run(env, 0.2)
    p2 = pk(env)["proposal"]
    assert p2 and p2["state"] == "cued" and cued(env) != ({}, [])


def test_expiry_withdraws_only_its_own_cue(env):
    fill(env)
    start(env, every_bars=16, expire_bars=2)
    run(env, 2.5)
    assert pk(env)["proposal"]["state"] == "cued"
    run(env, 4.5)                                         # past 2 bars
    assert pk(env)["proposal"] is None and pk(env)["expired"] == 1 and pk(env)["ignored"] == 1
    assert cued(env) == ({}, [])


def test_a_cue_the_human_changed_is_theirs_and_is_never_withdrawn(env):
    fill(env)
    start(env, every_bars=16, expire_bars=2)
    run(env, 2.5)
    p = pk(env)["proposal"]
    other = next(c for c in range(4) if c != p["cells"][0][1])
    env.submit(dict(cmd="cue_cell", deck=0, layer=0, column=other))
    run(env, 0.2)
    mine = cued(env)
    assert pk(env)["edited"] == 1 and pk(env)["proposal"] is None
    run(env, 6.0)
    assert cued(env) == mine                              # still the operator's cue after the expiry time
    assert pk(env)["expired"] == 0


def test_skip_withdraws_and_next_gives_another_idea(env):
    fill(env)
    start(env, every_bars=16, expire_bars=16)
    run(env, 2.5)
    first = pk(env)["proposal"]
    env.submit(dict(cmd="copilot_next"))
    run(env, 0.1)
    second = pk(env)["proposal"]
    assert second and second["id"] != first["id"] and second["state"] == "cued"
    assert (second["column"], second["cells"]) != (first["column"], first["cells"]) and pk(env)["nexts"] == 1
    env.submit(dict(cmd="copilot_skip"))
    run(env, 0.1)
    c = pk(env)
    assert c["proposal"] is None and c["skipped"] == 1 and cued(env) == ({}, [])


def test_ignored_ideas_make_it_propose_less_often_and_a_take_resets(env):
    fill(env)
    start(env, every_bars=4, expire_bars=2)
    for _ in range(40):
        run(env, 2.0)
        if pk(env)["ignored"] >= 3:
            break
    assert pk(env)["effective_every_bars"] == 8
    for _ in range(40):                                   # wait for the next idea and take it
        run(env, 0.5)
        if pk(env)["proposal"] and pk(env)["proposal"]["state"] == "cued":
            break
    env.submit(dict(cmd="go", unit="now"))
    run(env, 0.1)
    assert pk(env)["taken"] == 1 and pk(env)["effective_every_bars"] == 4


def test_ai_source_without_a_hook_falls_back_to_the_pilot_with_a_note(env):
    fill(env)
    start(env, source="ai")
    run(env, 2.5)
    c = pk(env)
    assert c["proposal"] and c["proposal"]["made_by"] == "pilot" and "Assistant" in c["note"]


def test_ai_source_picks_among_the_pilots_options_with_a_fake_hook(env):
    fill(env)
    calls = []
    env.copilot_ai = lambda ctx, done: calls.append((ctx, done))
    start(env, source="ai")
    run(env, 2.5)
    assert len(calls) == 1 and calls[0][0]["ask"] == "pick" and len(calls[0][0]["options"]) >= 2
    assert pk(env)["thinking"] is True and pk(env)["proposal"] is None
    calls[0][1]({"pick": 2, "why": "cooler colours for the break"})
    run(env, 0.1)
    p = pk(env)["proposal"]
    assert p["made_by"] == "ai" and p["why"] == "cooler colours for the break" and p["label"] == calls[0][0]["options"][1]["label"]
    assert p["state"] == "cued" and pk(env)["thinking"] is False


def test_both_asks_for_a_direction_and_the_pilot_proposes_at_once(env):
    fill(env)
    calls = []
    env.copilot_ai = lambda ctx, done: calls.append((ctx, done))
    start(env, source="both")
    run(env, 2.5)
    assert calls and calls[0][0]["ask"] == "direction" and pk(env)["proposal"]
    calls[0][1]({"style": "calm", "tags": ["water"]})
    run(env, 0.1)
    assert env.copilot.brain._direction == {"style": "calm", "tags": ["water"]}


def test_waits_while_the_full_show_plays_and_switching_off_takes_back_its_cue(env):
    fill(env)
    start(env, every_bars=16, expire_bars=16)
    run(env, 2.5)
    assert pk(env)["proposal"]["state"] == "cued"
    env.submit(dict(cmd="copilot", on=False))
    run(env, 0.1)
    assert pk(env)["proposal"] is None and cued(env) == ({}, [])
    env.submit(dict(cmd="showpilot", on=True, scene_bars=4))
    start(env)
    run(env, 6.0)
    assert pk(env)["proposal"] is None and "Full show" in pk(env)["note"]
    assert env.live()["showpilot"]["paused_by_operator"] is False     # copilot commands do not pause the Full show


def test_assistant_hook_and_rule():
    from stage import assistant as sa
    assert "copilot" in sa.COMMANDS and "RULE" in sa.COMMANDS["copilot"]["what"]
    assert sa.check_command(dict(cmd="copilot", on=True, every_bars=8, source="pilot")) == dict(cmd="copilot", on=True, every_bars=8, source="pilot")
    with pytest.raises(ValueError):
        sa.check_command(dict(cmd="copilot", on=True, every_bars=7))
    assert sa.asks_for_copilot("switch the co-pilot on") and sa.asks_for_copilot("copilot every 8 bars please")
    assert not sa.asks_for_copilot("switch the autopilot on") and not sa.asks_for_copilot("play the full show")


def test_assistant_pick_hook_with_a_fake_backend(tmp_path):
    import threading
    from stage import assistant as sa
    from stage import assistant_backends as sb
    t = [1000.0]
    eng = se.Engine(tmp_path / "lib", tmp_path / "state", clock=Clock(now=lambda: t[0]), now=lambda: t[0])
    try:
        b = sb.FakeBackend(['{"pick": 2, "why": "a softer look for the break"}'])
        a = sa.Assistant(eng, None, b, now=lambda: t[0], poll=False)
        assert eng.copilot_ai is not None
        ctx = dict(ask="pick", energy=0.4, phase="break", options=[dict(n=1, label="Column 1: Fire", energy=0.8),
                                                                   dict(n=2, label="Column 2: Waves", energy=0.3)])
        got, ev = [], threading.Event()
        a.copilot_ai(ctx, lambda d: (got.append(d), ev.set()))
        assert ev.wait(5) and got == [None]                # the assistant is off: no answer, the pilot carries on
        a.set_settings(enabled=True, backend=b.name)
        got.clear()
        ev.clear()
        a.copilot_ai(ctx, lambda d: (got.append(d), ev.set()))
        assert ev.wait(5) and got[0] == {"pick": 2, "why": "a softer look for the break"}
        assert "Column 2: Waves" in b.prompts[-1] and "co-pilot" in b.prompts[-1]
    finally:
        eng.close()


def test_assistant_answer_with_copilot_on_is_rejected_unless_requested(tmp_path):
    import json
    import time
    from stage import assistant as sa
    from stage import assistant_backends as sb
    t = [1000.0]
    eng = se.Engine(tmp_path / "lib", tmp_path / "state", clock=Clock(now=lambda: t[0]), now=lambda: t[0])
    try:
        ans = json.dumps(dict(mode="suggest", say="ok", steps=[], commands=[dict(cmd="copilot", on=True)], highlight=[]))
        b = sb.FakeBackend([ans, ans])
        a = sa.Assistant(eng, None, b, now=lambda: t[0], poll=False)
        a.set_settings(enabled=True, backend=b.name)
        results = []
        for text in ("make it nice", "switch the co-pilot on"):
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


# ================================================================ review 2026-12-10: late AI picks, the clock, what plays

def option_column(ctx, n):
    return int(ctx["options"][n - 1]["where"].split()[1]) - 1      # "column 3" -> 2


def ask_ai(env, **cfg):
    fill(env)
    calls = []
    env.copilot_ai = lambda ctx, done: calls.append((ctx, done))
    start(env, source="ai", every_bars=16, expire_bars=8, **cfg)
    run(env, 2.5)
    assert len(calls) == 1 and calls[0][0]["ask"] == "pick"
    return calls[0]


def test_a_late_ai_pick_waits_for_a_pending_launch_and_is_never_the_column_just_launched(env):
    ctx, done = ask_ai(env)
    col = option_column(ctx, 1)
    env.submit(dict(cmd="cue_column", deck=0, column=col))        # the operator launches option 1 himself meanwhile
    env.submit(dict(cmd="go", unit="bar"))
    run(env, 0.1)
    assert env.live()["transport"]["pending"]
    done({"pick": 1, "why": "the one you just launched"})
    run(env, 0.2)
    assert pk(env)["proposal"] is None and cued(env) == ({}, [])    # never while a launch waits
    run(env, 2.5)                                                    # it landed
    assert {v["cell"][1] for v in env.live()["transport"]["playing"].values()} == {col}
    p = pk(env)["proposal"]
    assert p and p["state"] == "cued" and p["column"] != col and p["made_by"] == "pilot"
    assert "no longer" in pk(env)["note"]


def test_a_late_ai_pick_whose_clips_are_gone_is_never_cued_as_stop_everything(env):
    ctx, done = ask_ai(env)
    col = option_column(ctx, 2)
    for l in range(2):
        env.submit(dict(cmd="slot_clear", deck=0, layer=l, column=col))
    run(env, 0.1)
    done({"pick": 2, "why": "those clips"})
    run(env, 0.2)
    p = pk(env)["proposal"]
    assert p and p["column"] != col and p["made_by"] == "pilot"
    clips, stops = cued(env)
    assert clips and all(v[1] == p["column"] for v in clips.values())


def test_a_late_ai_pick_that_still_stands_is_cued_from_the_grid_as_it_is_now(env):
    ctx, done = ask_ai(env)
    col = option_column(ctx, 2)
    env.submit(dict(cmd="slot_clear", deck=0, layer=1, column=col))       # one clip of the option went: the rest still stands
    run(env, 0.1)
    done({"pick": 2, "why": "still good"})
    run(env, 0.2)
    p = pk(env)["proposal"]
    assert p["made_by"] == "ai" and p["column"] == col and p["cells"] == [[0, col]]
    assert cued(env)[0] == {"0": [0, col]}


def test_a_cue_with_no_clip_in_it_is_taken_back_not_kept_as_an_idea():
    c = cp.CoPilot()
    c.configure(dict(cmd="copilot", on=True))
    choice = dict(key=("col", 0), cells=[[0, 0]], cmds=[dict(cmd="cue_column", deck=0, column=0)], where="column 1")
    assert c._propose(choice, {}, cp.EMPTY, "ai", "why", "") == choice["cmds"]
    back = c.placed(dict(cued={}, cued_stops=[0, 1, 2]))            # the clips went: the cue would stop every layer
    assert back == [dict(cmd="uncue", layer=l) for l in range(3)]
    assert c.proposal is None and "could not be cued" in c.note


def test_what_already_plays_is_never_proposed(env):
    fill(env, cols=1, layers_=1)
    env.submit(dict(cmd="cue_cell", deck=0, layer=0, column=0))
    env.submit(dict(cmd="go", unit="now"))
    run(env, 0.2)
    start(env)
    seen = []
    run(env, 10.0, watch=lambda e: seen.append(pk(e)["proposal"]))
    assert not any(seen) and "already plays" in pk(env)["note"]
    assert cued(env) == ({}, [])


def test_a_beat_that_jumps_backwards_keeps_the_ideas_coming_and_expiring(env):
    fill(env)
    start(env, every_bars=4, expire_bars=16)
    run(env, 24.0)                                                   # 12 bars
    assert pk(env)["proposal"]
    env.submit(dict(cmd="resync"), source="assistant")              # as MIDI Start or a Link join: beat 0 again
    run(env, 0.2)
    c = pk(env)
    assert c["next_in_bars"] <= c["effective_every_bars"]          # (ignored ideas may have slowed it down)
    assert c["proposal"] and c["proposal"]["expires_in_bars"] <= 16
    ids = set()
    run(env, 34.0, watch=lambda e: ids.add((pk(e)["proposal"] or {}).get("id")))
    assert len(ids - {None}) >= 2                                    # new ideas on the new time line


def test_a_beat_that_jumps_backwards_does_not_strand_a_request_to_the_ai():
    c = cp.CoPilot()
    c.configure(dict(cmd="copilot", on=True, source="ai", every_bars=4))
    st = dict(deck=0, columns=4, layers=[dict(fx=False, ignore=False, opacity=1.0, effects=[])],
              cells=[[0, k, f"c{k}", f"C{k}"] for k in range(4)], playing={}, library=[])
    cue = dict(cued={}, cued_stops=[], pending=None)
    for k in range(40 * 8):
        c.tick(100.0 + k / 8, 4, dict(level=0.5, kick_n=float(k // 8)), st, cue)
        if c._ai_wait:
            c.wants_ai()
            break
    assert c._ai_wait
    for k in range(5 * 4 * 8):                                       # the beat is 0 again; four bars later it gives up waiting
        out = c.tick(k / 8, 4, dict(level=0.5, kick_n=float(k // 8)), st, cue)
        if out:
            break
    assert out and c.proposal["made_by"] == "pilot"
