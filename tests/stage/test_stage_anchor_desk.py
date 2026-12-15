"""The engine's anchors desk (stage/anchor_desk.py): the command, background placing, the placing tool's pictures."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage import anchor_agent as ag  # noqa: E402
from stage import anchor_desk as ad  # noqa: E402
from stage import anchors as an  # noqa: E402
from test_stage_anchor_agent import Finder, write_model  # noqa: E402
from test_stage_anchor_find import head  # noqa: E402

FACE = dict(eye_l=[-0.25, 0.3, 0.6], eye_r=[0.25, 0.3, 0.6], mouth=[0.0, -0.2, 0.65])


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(ag, "PANEL", 160)
    monkeypatch.setattr(ag, "VIEW", 224)


@pytest.fixture()
def rig(tmp_path):
    folder = tmp_path / "models"
    t = head(40)
    for n in ("alpha", "beta"):
        write_model(folder, n, t)
    write_model(folder, "egg", head(30, dents=False))
    log = []
    desk = ad.AnchorDesk(lambda: folder, emit=lambda kind, **f: log.append((kind, f)), work=tmp_path / "work")
    yield desk, folder, log
    desk.close()


def wait(desk, s=60.0):
    t0 = time.monotonic()
    while not desk.idle():
        assert time.monotonic() - t0 < s
        time.sleep(0.02)


def test_setting_and_clearing_by_hand(rig):
    desk, folder, log = rig
    desk.command(dict(model="alpha", op="set", points=FACE), who="panel")
    wait(desk)                                                       # (on the desk's thread: the shape is looked at)
    got = an.load(folder, "alpha")
    assert got["provenance"]["method"] == "hand" and got["provenance"]["agent"] == "panel"
    assert log[-1] == ("anchors", dict(model="alpha", status="placed", method="hand"))
    desk.command(dict(model="model:alpha", op="clear"))
    assert an.load(folder, "alpha") is None and log[-1][1]["status"] == "cleared"


@pytest.mark.parametrize("c, word", [
    (dict(model="alpha", op="move"), "op must be"),
    (dict(model="nope", op="clear"), "must be a 3D model"),
    (dict(model="../alpha", op="clear"), "must be a 3D model"),
    (dict(model=7, op="clear"), "must be a 3D model"),
    (dict(model="alpha", op="set", points=dict(a=[0, 0, 0], b=[0.3, 0, 0], c=[0.6, 0, 0])), "line"),
    (dict(model="alpha", op="set"), "three named points"),
])
def test_bad_commands_are_refused_with_a_reason(rig, c, word):
    with pytest.raises(ValueError, match=word):
        rig[0].command(c)


def test_finding_from_the_shape_runs_in_the_background_and_is_flagged(rig):
    desk, folder, log = rig
    desk.command(dict(model="alpha", op="find"))
    wait(desk)
    got = an.load(folder, "alpha")
    assert got["provenance"]["method"] == "geometry" and got["provenance"]["confidence"] <= 0.4
    assert log[-1][1]["status"] == "placed" and log[-1][1]["note"] == "check them by eye"
    desk.command(dict(model="egg", op="find"))
    wait(desk)
    assert an.load(folder, "egg") is None and log[-1][1]["status"] == "failed" and "by hand" in log[-1][1]["note"]


def test_place_uses_the_agent_when_there_is_one_and_the_shape_when_not(rig):
    desk, folder, log = rig
    desk.command(dict(model="alpha", op="place"), who="panel")
    wait(desk)
    assert an.load(folder, "alpha")["provenance"]["method"] == "geometry"
    desk.agent = Finder()
    desk.agent.folder = folder
    desk.command(dict(model="beta", op="place"), who="panel")
    assert desk.status()["busy"] in ("beta", None) and desk.status()["agent"] == "finder"
    wait(desk)
    assert an.load(folder, "beta")["provenance"]["method"] == "agent" and log[-1][1]["calls"] == 2
    st = desk.status()
    assert st["busy"] is None and st["queued"] == 0 and st["recent"][-1]["model"] == "beta"


def test_models_joining_a_chain_are_placed_once_and_not_past_the_limit(rig, monkeypatch):
    desk, folder, log = rig
    desk.agent = Finder()
    desk.agent.folder = folder
    an.save(folder, "beta", FACE)
    assert desk.auto is False and desk.want(["model:alpha"]) == []                     # off unless asked for
    desk.auto = True
    assert desk.want(["model:alpha", "model:beta", "clip:x", None]) == ["alpha"]       # beta has anchors already
    wait(desk)
    calls = desk.agent.calls
    assert an.load(folder, "alpha") is not None and calls >= 2
    an.save(folder, "alpha", None)
    assert desk.want(["model:alpha"]) == [] and desk.agent.calls == calls              # once per run, even when cleared
    monkeypatch.setattr(ad, "LIMIT", 1)
    assert desk.want(["model:egg"]) == []                                              # the run's limit is used up
    assert desk.status()["auto_used"] == 1
    desk.auto = False
    assert desk.want(["model:egg"]) == []


def test_a_broken_agent_does_not_end_the_background(rig):
    desk, folder, log = rig

    def boom(prompt, images, meta=None):
        raise RuntimeError("boom")
    desk.agent = boom
    desk.command(dict(model="alpha", op="place"), who="panel")
    wait(desk)
    assert log[-1][1]["status"] == "failed" and "RuntimeError" in log[-1][1]["note"]
    desk.agent = None
    desk.command(dict(model="alpha", op="find"))
    wait(desk)
    assert an.load(folder, "alpha") is not None


def test_the_placing_tool_s_pictures_and_picks(rig):
    desk, folder, _ = rig
    png = desk.view_png("alpha", "A", marks=[(1, [0.0, 0.0, 0.7])])
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 2000
    hit = desk.pick("alpha", "A", ad.VIEW / 2, ad.VIEW / 2)
    assert abs(hit[0]) < 0.03 and abs(hit[1]) < 0.03 and hit[2] > 0.6               # the middle of the front
    assert desk.pick("alpha", "C", ad.VIEW / 2, ad.VIEW / 2)[2] < -0.6               # and of the back
    assert desk.pick("alpha", "A", 3, 3) is None
    with pytest.raises(ValueError, match="side"):
        desk.pick("alpha", "Z", 1, 1)
    info = desk.info("alpha")
    assert info == dict(model="alpha", anchored=False, views=list("ABCDEF"), size=ad.VIEW)
    desk.command(dict(model="alpha", op="set", points=FACE))
    wait(desk)
    info = desk.info("model:alpha")
    assert info["anchored"] and info["points"]["mouth"] == [0.0, -0.2, 0.65] and info["provenance"]["method"] == "hand"
    rows = {r["model"]: r for r in desk.listing()}
    assert rows["alpha"]["anchored"] and rows["alpha"]["method"] == "hand" and not rows["egg"]["anchored"]


def test_closing_ends_the_thread(rig):
    desk, folder, _ = rig
    desk.command(dict(model="alpha", op="find"))
    wait(desk)
    t = desk._thread
    desk.close()
    t.join(5.0)
    assert not t.is_alive()
    desk.command(dict(model="beta", op="find"))                      # after closing nothing is started
    assert desk.idle()


def test_every_placing_with_the_agent_counts_whoever_asked_and_only_the_operator_allows_more(rig, monkeypatch):
    desk, folder, log = rig
    desk.agent = Finder()
    desk.agent.folder = folder
    desk.auto = True                                                 # Stage was started with --anchor-agent on
    monkeypatch.setattr(ad, "LIMIT", 2)
    desk.command(dict(model="alpha", op="place"), who="mcp")
    wait(desk)
    desk.command(dict(model="alpha", op="place"), who="panel")       # the operator's count too, and so does the same model again
    wait(desk)
    assert desk.status()["auto_used"] == 2 and desk.status()["auto_limit"] == 2
    calls = desk.agent.calls
    for who in ("mcp", "panel", "agent"):                            # used up: for everybody, whatever the sender calls itself
        with pytest.raises(ValueError, match="this run already"):
            desk.command(dict(model="beta", op="place"), who=who)
    assert desk.want(["model:beta"]) == []                           # and for the automatic way
    desk.command(dict(model="beta", op="find"), who="mcp")           # the shape alone costs nothing
    wait(desk)
    assert desk.agent.calls == calls and an.load(folder, "beta")["provenance"]["method"] == "geometry"
    # more: the operator's, and only with the confirming yes
    for who in ("mcp", "assistant", "agent", None, "osc"):
        with pytest.raises(ValueError, match="operator"):
            desk.command(dict(op="more", confirm=True), who=who)
    for c in (dict(op="more"), dict(op="more", confirm="yes"), dict(op="more", confirm=1)):
        with pytest.raises(ValueError, match="confirm"):
            desk.command(c, who="panel")
    assert desk.status()["auto_limit"] == 2
    desk.command(dict(op="more", confirm=True), who="panel")
    assert desk.status()["auto_limit"] == 4 and log[-1] == ("anchors", dict(
        status="allowed", note="4 placings with the vision agent are allowed this run now"))
    desk.command(dict(model="beta", op="place"), who="mcp")
    wait(desk)
    assert desk.agent.calls > calls and desk.status()["auto_used"] == 3


def test_an_ai_may_not_change_anchors_placed_by_hand_and_what_it_sets_is_not_called_hand(rig):
    desk, folder, log = rig
    desk.command(dict(model="alpha", op="set", points=FACE), who="panel")
    wait(desk)
    for who in ("mcp", "assistant", "agent"):
        for c in (dict(model="alpha", op="set", points=dict(FACE, mouth=[0.0, -0.3, 0.6])), dict(model="alpha", op="clear"),
                  dict(model="alpha", op="find"), dict(model="alpha", op="place")):
            with pytest.raises(ValueError, match="placed by hand"):
                desk.command(c, who=who)
    wait(desk)
    assert an.load(folder, "alpha")["points"][2].tolist() == [0.0, -0.2, 0.65]      # untouched
    desk.command(dict(model="beta", op="set", points=FACE), who="mcp")
    wait(desk)
    got = an.load(folder, "beta")["provenance"]
    assert got["method"] == "agent" and got["agent"] == "mcp"        # an AI's points are an agent's, so it may correct them
    desk.command(dict(model="beta", op="set", points=dict(FACE, mouth=[0.0, -0.3, 0.6])), who="mcp")
    wait(desk)
    assert an.load(folder, "beta")["points"][2].tolist() == [0.0, -0.3, 0.6]
    bak = an.path_of(folder, "beta").with_name("beta.anchors.json.bak")
    assert json.loads(bak.read_text("utf-8"))["points"]["mouth"] == [0.0, -0.2, 0.65]     # and the one before is kept
    desk.command(dict(model="alpha", op="clear"), who="panel")       # the operator may, always
    assert an.load(folder, "alpha") is None


def test_eyes_set_the_wrong_way_round_are_saved_with_a_warning(rig):
    desk, folder, log = rig
    wrong = dict(FACE, eye_l=FACE["eye_r"], eye_r=FACE["eye_l"])
    desk.command(dict(model="alpha", op="set", points=wrong), who="panel")
    wait(desk)
    got = an.load(folder, "alpha")
    assert got["points"][0].tolist() == FACE["eye_r"]                # as given: a person's marks are not changed for them
    assert any("look swapped" in n for n in got["provenance"]["notes"]) and "look swapped" in log[-1][1]["note"]
    desk.command(dict(model="beta", op="set", points=FACE), who="panel")
    wait(desk)
    assert "notes" not in an.load(folder, "beta")["provenance"] and "note" not in log[-1][1]


def test_a_side_s_picture_is_drawn_once_and_marks_and_clicks_use_it(rig, monkeypatch):
    desk, folder, _ = rig
    n = []
    real = ad._af.raster
    monkeypatch.setattr(ad._af, "raster", lambda *a, **k: (n.append(1), real(*a, **k))[1])
    plain = desk.view_png("alpha", "A")
    marked = desk.view_png("alpha", "A", marks=[(1, [0.0, 0.0, 0.7])])
    assert desk.view_png("alpha", "A") == plain and marked != plain  # the kept picture is not drawn on
    assert desk.pick("alpha", "A", ad.VIEW / 2, ad.VIEW / 2)[2] > 0.6
    assert len(n) == 1
    desk.view_png("alpha", "B")
    assert len(n) == 2
    write_model(folder, "alpha", head(30))                           # the file changes: drawn anew
    import os
    st = (folder / "alpha.glb").stat()
    os.utime(folder / "alpha.glb", ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    desk.view_png("alpha", "A")
    assert len(n) == 3


def test_the_vision_agent_is_opt_in_an_ai_gets_the_shape_alone_until_stage_is_started_with_it_on(rig):
    desk, folder, log = rig
    desk.agent = Finder()
    desk.agent.folder = folder
    assert desk.auto is False and desk.status()["auto"] is False
    for who in ("mcp", "assistant", "agent", None, "osc"):           # anything but a person at the panel
        an.save(folder, "alpha", None)
        desk.command(dict(model="alpha", op="place"), who=who)
        wait(desk)
        assert desk.agent.calls == 0, who
        got = an.load(folder, "alpha")
        assert got["provenance"]["method"] == "geometry" and "--anchor-agent on" in " ".join(got["provenance"]["notes"])
    assert desk.status()["auto_used"] == 0                           # nothing of the run's allowance was spent
    desk.command(dict(model="beta", op="place"), who="panel")        # a person's click is the asking, for that one model
    wait(desk)
    assert desk.agent.calls >= 2 and an.load(folder, "beta")["provenance"]["method"] == "agent"
    calls = desk.agent.calls
    desk.auto = True
    an.save(folder, "alpha", None)
    desk.command(dict(model="alpha", op="place"), who="mcp")
    wait(desk)
    assert desk.agent.calls > calls and an.load(folder, "alpha")["provenance"]["method"] == "agent"
