"""The theme desk (stage/themedesk.py): the `theme` command's state, without an engine."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage import themedesk as td  # noqa: E402
from test_stage_themeshow import LIB, MODELS, Picker  # noqa: E402


def desk(chooser=None, lib=LIB, models=MODELS, events=None):
    return td.ThemeDesk(lambda: (lib, models), post=lambda fn: fn(), spawn=lambda fn: fn(), chooser=chooser,
                        emit=(lambda kind, **f: events.append((kind, f))) if events is not None else None)


def ctx(cells=None, layers=(0, 1), columns=8, bpm=120.0, bar_beats=4):
    return lambda: dict(grid=dict(deck=0, columns=columns, layers=list(layers), cells=dict(cells or {})), bpm=bpm, bar_beats=bar_beats)


def cmd(d, who="panel", ctx_=None, **c):
    return d.command(dict(cmd="theme", **c), who=who, ctx=ctx_ or ctx())


def test_a_plan_is_made_off_the_render_thread_and_shown_in_the_status():
    jobs, ev = [], []
    d = td.ThemeDesk(lambda: (LIB, MODELS), post=jobs.append, spawn=lambda fn: fn(), emit=lambda kind, **f: ev.append((kind, f)))
    assert d.status() == dict(busy=False, error=None, plan=None, run=None, notes=[], model=False, rev=0)
    assert cmd(d, op="plan", theme="Human Evolution", chapters=4) is None
    assert d.status()["busy"] is True and d.status()["plan"] is None and len(jobs) == 1
    with pytest.raises(ValueError, match="still planning"):
        cmd(d, op="plan", theme="Ocean")
    jobs.pop()()
    s = d.status()
    assert s["busy"] is False and s["plan"]["theme"] == "Human Evolution" and s["plan"]["planner"] == "rules" and s["rev"] == 1
    assert len(s["plan"]["chapters"]) == 4 and json.loads(json.dumps(s)) == s
    assert s["plan"]["chapters"][0]["items"][0]["title"] in ("Gibbon skull", "Orangutan skull")      # the panel shows names, not ids
    assert ev == [("theme", dict(what="planned", theme="Human Evolution", planner="rules", chapters=4, matched=s["plan"]["matched"],
                                 fillers=0, by="panel"))]


def test_a_bad_brief_is_refused_at_once_and_nothing_changes():
    d = desk()
    for bad in (dict(op="plan"), dict(op="plan", theme="x", chapters=99), dict(op="plan", theme="x", planner="cloud"), dict(op="dance"), dict()):
        with pytest.raises(ValueError, match="theme"):
            cmd(d, **bad)
    assert d.status()["plan"] is None and d.status()["busy"] is False


def test_planning_with_the_local_model_and_what_happens_without_one():
    ev = []
    p = Picker(["neon", "sparks"])
    d = desk(chooser=p, events=ev)
    assert d.status()["model"] is True
    cmd(d, op="plan", theme="Midnight ride", chapters=3, planner="model")
    s = d.status()
    assert s["plan"]["planner"] == "model" and p.asked and ev[-1][1]["asked"] == len(p.asked) and ev[-1][1]["used"] >= 2
    d2 = desk()
    cmd(d2, op="plan", theme="Human Evolution", chapters=4, planner="model")
    s2 = d2.status()
    assert s2["plan"]["planner"] == "rules" and "no local model" in s2["plan"]["notes"][0]


def test_a_model_is_given_a_time_budget_and_then_the_rules_take_over():
    t = [0.0]

    def slow(q, o):
        t[0] += 40.0
        return 0
    d = td.ThemeDesk(lambda: (LIB, MODELS), post=lambda fn: fn(), spawn=lambda fn: fn(), chooser=slow, clock=lambda: t[0])
    cmd(d, op="plan", theme="Human Evolution", planner="model")
    assert t[0] <= td.MODEL_BUDGET_S + 40.0 and d.status()["plan"] is not None


def test_nothing_to_show_is_an_error_in_the_status_not_a_crash():
    d = desk(lib=[], models=[])
    cmd(d, op="plan", theme="Ocean")
    assert "nothing to show" in d.status()["error"] and d.status()["plan"] is None and d.status()["busy"] is False

    def boom():
        raise OSError("disk")
    d = td.ThemeDesk(boom, post=lambda fn: fn(), spawn=lambda fn: fn())
    cmd(d, op="plan", theme="Ocean")
    assert "OSError" in d.status()["error"] and d.status()["busy"] is False


def test_a_whole_plan_can_be_set_by_hand_or_by_an_agent_and_is_checked():
    d = desk()
    plan = dict(theme="Apes", chapters=[dict(items=["model:gibbon_skull", "c:bones"]), dict(items=["model:lincoln"])], planner="rules")
    cmd(d, op="set", plan=plan, who="mcp")
    assert d.status()["plan"]["planner"] == "agent" and d.status()["error"] is None
    cmd(d, op="set", plan=plan)
    assert d.status()["plan"]["planner"] == "hand" and d.status()["rev"] == 2
    ev = []
    d2 = desk(events=ev)                                   # a sender Stage does not know (a script with the token): not "a hand"
    for who in (None, "http", "something"):
        cmd(d2, op="set", plan=plan, who=who)
        assert d2.status()["plan"]["planner"] == "unknown" and ev[-1][1]["by"] == (who or "unknown")
    cmd(d2, op="plan", theme="Apes", who=None)
    assert ev[-1][1]["by"] == "unknown"
    cmd(d, op="set", plan=dict(plan, chapters=[dict(items=["c:nope"])]))
    assert "not in the library" in d.status()["error"] and d.status()["plan"]["theme"] == "Apes" and d.status()["rev"] == 2
    with pytest.raises(ValueError, match="plan"):
        cmd(d, op="set")


def started(d=None, **k):
    d = d or desk()
    cmd(d, op="plan", theme="Human Evolution", chapters=4, chapter_bars=8)
    return d, cmd(d, op="start", **k)


def test_start_places_the_chapters_switches_the_full_show_on_and_gives_directions():
    ev = []
    d, out = started(desk(events=ev))
    assert out["pilot_on"] is True and out["rec"] is None and out["place"]
    assert all(c["cmd"] in ("slot_from_model", "slot_from_library") for c in out["place"])
    s = d.status()
    assert s["run"]["chapter"] == 0 and s["run"]["of"] == 4 and s["run"]["columns"] == [0, 1, 2, 3]
    assert len(s["notes"]) == 1 and s["notes"][0].startswith("4 of the 3D models have no anchors") and out["face"] == []
    assert ev[-1] == ("theme", dict(what="started", theme="Human Evolution", chapters=4, placed=len(out["place"]), columns=[0, 1, 2, 3],
                                    loop=False, by="panel"))
    first = d.frame(10, False, True)
    assert first["chapter"] == 0 and first["columns"] == [0] and first["style"] == "calm"
    assert d.frame(11, False, True) is None
    assert ev[-1] == ("theme", dict(what="chapter", chapter=0, of=4, title=first["title"], column=0))
    assert d.frame(17, False, True)["chapter"] == 1
    assert ev[-1] == ("theme", dict(what="chapter", chapter=1, of=4, title=d.status()["run"]["title"], column=1))


def test_the_story_waits_while_the_full_show_is_off_or_paused():
    d, _ = started()
    d.frame(0, False, True)
    for bar in range(1, 60):
        assert d.frame(bar, False, False) is None
    assert d.status()["run"]["chapter"] == 0
    assert d.frame(60, False, True) is None and d.frame(65, False, True) is None and d.frame(66, False, True)["chapter"] == 1   # the wait is not counted


def test_start_needs_a_plan_and_room_in_the_grid():
    d = desk()
    with pytest.raises(ValueError, match="plan a theme first"):
        cmd(d, op="start")
    cmd(d, op="plan", theme="Human Evolution", chapters=4)
    full = {(l, c): "c:x" for l in (0, 1) for c in range(8)}
    with pytest.raises(ValueError, match="no room"):
        cmd(d, op="start", ctx_=ctx(full))
    assert d.status()["run"] is None
    out = cmd(d, op="start", ctx_=ctx(columns=2))
    assert d.status()["run"]["columns"] == [0, 1, None, None] and "room for 2 of 4" in d.status()["notes"][0] and out["place"]


def test_skip_hold_reorder_and_stop():
    ev = []
    d, _ = started(desk(events=ev))
    d.frame(0, False, True)
    assert cmd(d, op="skip") is None and d.frame(1, False, True)["chapter"] == 1
    cmd(d, op="skip", by=-1)
    assert d.frame(2, False, True)["chapter"] == 0
    cmd(d, op="hold", on=True)
    assert d.status()["run"]["hold"] is True and all(d.frame(b, False, True) is None for b in range(3, 40))
    cmd(d, op="hold", on=False)
    cmd(d, op="reorder", order=[0, 3, 1])
    assert d.status()["run"]["order"] == [0, 3, 1]
    for bad in (dict(op="reorder", order=[9]), dict(op="reorder"), dict(op="hold"), dict(op="hold", on="yes"), dict(op="skip", by=3)):
        with pytest.raises(ValueError, match="theme"):
            cmd(d, **bad)
    out = cmd(d, op="stop")
    assert out == dict(place=[], pilot_on=None, rec=None, clear=True) and d.status()["run"] is None and d.status()["plan"] is not None
    assert ev[-1] == ("theme", dict(what="stopped", by="panel"))
    for op in ("skip", "hold", "reorder", "stop"):
        with pytest.raises(ValueError, match="no theme show is running"):
            cmd(d, op=op, on=True, order=[0])


def test_a_new_plan_does_not_touch_the_show_that_runs():
    d, _ = started()
    d.frame(0, False, True)
    cmd(d, op="plan", theme="the ocean", chapters=3)
    assert d.status()["plan"]["theme"] == "the ocean" and d.status()["run"]["theme"] == "Human Evolution" and d.status()["run"]["of"] == 4


def test_record_fits_the_story_to_the_length_and_asks_for_a_recording_with_credits():
    ev = []
    d = desk(events=ev)
    cmd(d, op="plan", theme="Human Evolution", chapters=4, chapter_bars=32)
    out = cmd(d, op="record", seconds=64, music="Test tone, CC0")
    assert out["pilot_on"] is True and out["place"]
    rec = out["rec"]
    assert rec["cmd"] == "rec" and rec["op"] == "start" and rec["seconds"] == 64
    assert rec["credits"][0] == 'Theme: "Human Evolution"' and "Music: Test tone, CC0" in rec["credits"] and "Made with EntheoLoom." in rec["credits"]
    assert any("skull" in ln.lower() and "CC0" in ln for ln in rec["credits"])
    assert d.status()["run"]["bars"] == [8, 8, 8, 8] and d.status()["run"]["recording"] is True     # 4 x 8 bars x 2 s = 64 s
    assert d.status()["plan"]["chapters"][0]["bars"] == 32                    # the plan itself keeps its lengths
    assert ev[-1][1]["what"] == "record" and ev[-1][1]["seconds"] == 64 and ev[-1][1]["bars"] == 32
    for bad, word in ((dict(seconds=5), "seconds"), (dict(seconds="60"), "seconds"), (dict(), "seconds"), (dict(seconds=20), "record longer"),
                      (dict(seconds=64, music=7), "music")):
        with pytest.raises(ValueError, match=word):
            cmd(desk_with_plan(), op="record", **bad)


def desk_with_plan():
    d = desk()
    cmd(d, op="plan", theme="Human Evolution", chapters=4)
    return d


def test_a_show_load_ends_the_run_and_keeps_the_plan():
    d, _ = started()
    d.reset_run()
    assert d.status()["run"] is None and d.status()["plan"] is not None


def test_who_may_do_what_is_said_by_the_desk():
    assert td.LIVE_OPS == frozenset(("start", "stop", "skip", "hold", "reorder", "record")) and td.OPS == ("plan", "set", "start", "stop", "skip", "hold", "reorder", "record")


def test_start_turns_the_models_it_places_to_face_the_camera_where_their_anchors_say_which_way_they_look():
    """A model with anchors is placed still (no spin), face-on or three-quarter; one without keeps its own spin (Stage
    does not know its front) and the notes say so."""
    from stage import anchors as an
    side = [[0.5, 0.3, 0.2], [0.5, 0.3, -0.2], [0.5, 0.0, 0.0]]                # a face that looks along +x
    models = [dict(m, anchors=side) if m["name"] in ("gibbon_skull", "lincoln") else m for m in MODELS]
    d = desk(models=models)
    cmd(d, op="plan", theme="Human Evolution", chapters=4)
    out = cmd(d, op="start")
    placed = {c["model"]: c for c in out["place"] if c["cmd"] == "slot_from_model"}
    assert {"gibbon_skull", "lincoln"} <= set(placed) and len(placed) == 4
    sets = {}
    for c in out["face"]:
        assert c["cmd"] == "set" and set(c) == {"cmd", "path", "value"}
        prefix, name = c["path"].rsplit("/", 1)
        sets.setdefault(prefix, {})[name] = c["value"]
    assert len(sets) == 2
    cols = d.status()["run"]["columns"]
    for name in ("gibbon_skull", "lincoln"):
        c = placed[name]
        got = sets[f"clip/0/{c['layer']}/{c['column']}/gen"]
        want = an.facing(side, offset=td.FACE_OFFSETS[cols.index(c["column"]) % len(td.FACE_OFFSETS)])
        assert got == dict(speed=0.0, turn=round(want["turn"], 4), tilt=round(want["tilt"], 4), roll=round(want["roll"], 4))
    assert td.FACE_OFFSETS[0] == 0.0 and all(abs(o) <= 0.25 for o in td.FACE_OFFSETS)       # face-on first; never past three-quarter
    note = [n for n in d.status()["notes"] if "anchors" in n]
    assert len(note) == 1 and "2 of the 3D models have no anchors" in note[0]
    assert cmd(desk(), op="plan", theme="Human Evolution") is None and "face" in out and cmd(d, op="stop")["clear"] is True
