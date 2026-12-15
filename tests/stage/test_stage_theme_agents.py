"""The theme show for agents and the mock: the assistant's `theme` command, the MCP tool `stage_theme`, the mock server."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage import assistant as sa  # noqa: E402
from stage import mcp_server as ms  # noqa: E402
from stage import themedesk as td  # noqa: E402
from test_stage_mcp import call, cmds, err, make_hub, mocks, text_of, wait_for  # noqa: E402,F401  (mocks is a fixture)


# ---------------------------------------------------------------- the assistant
def test_the_assistant_may_send_theme_commands_and_every_field_is_checked():
    assert sa.COMMANDS["theme"]["allow"] is True and "theme" in sa.allowed_commands()
    assert "- theme:" in sa.build_manual()
    c = sa.check_command(dict(cmd="theme", op="plan", theme="Human Evolution", chapters=4, chapter_bars=16, planner="model"))
    assert c == dict(cmd="theme", op="plan", theme="Human Evolution", chapters=4, chapter_bars=16, planner="model")
    with pytest.raises(Exception, match="Theme sheet"):                  # a recording is never the Assistant's to start (as `rec`)
        sa.check_command(dict(cmd="theme", op="record"))
    with pytest.raises(Exception):
        sa.check_command(dict(cmd="theme", op="record", seconds=120))
    line = sa.build_manual().split("- theme:")[1].split("\n")[0]
    assert "record" not in line and "seconds" not in line
    assert sa.check_command(dict(cmd="theme", op="reorder", order=[2, 0, 1]))["order"] == [2, 0, 1]
    for bad in (dict(op="set", plan={}), dict(op="dance"), dict(op="plan", theme=7), dict(op="plan", theme="x" * 300), dict(op="plan", theme="x", chapters=99),
                dict(op="plan", theme="x", chapter_bars=5), dict(op="plan", theme="x", planner="cloud"), dict(op="skip", by=4), dict(op="hold", on="yes"),
                dict(op="reorder", order=["a"]), dict(op="record", seconds=5), dict(op="record", seconds=10 ** 6), dict(op="plan", theme="x", junk=1), dict()):
        with pytest.raises(Exception):
            sa.check_command(dict(cmd="theme", **bad))


def test_only_planning_is_harmless_everything_else_changes_the_output():
    assert sa.next_refusal(dict(cmd="theme", op="plan", theme="x")) == ""
    for op in ("start", "stop", "skip", "hold", "reorder", "record"):
        assert "changes the output" in sa.next_refusal(dict(cmd="theme", op=op)), op


def test_the_assistant_starts_a_theme_show_only_when_the_operator_s_words_ask_for_one():
    for text in ("start the theme show", "Play a show on the theme Human Evolution", "a themed show about the ocean please",
                 "start a theme show about oceans", "Theme-show: apes", "a show about the theme of fire", "show on a theme, please"):
        assert sa.asks_for_theme(text), text
    for text in ("make it calmer", "play the full show", "start", "record a video", "", None, 7,
                 "change the colour theme", "make the theme darker", "what theme is this clip",       # the word alone is not the show
                 "start a story show about oceans", "THEME: apes"):
        assert not sa.asks_for_theme(text), text
    assert sa.theme_needs_ask(dict(cmd="theme", op="start")) is True
    for c in (dict(cmd="theme", op="plan", theme="x"), dict(cmd="theme", op="stop"), dict(cmd="theme", op="skip"), dict(cmd="go"), None):
        assert sa.theme_needs_ask(c) is False
    src = (ROOT / "stage" / "assistant.py").read_text("utf-8")
    assert 'theme_needs_ask(c) and not asks_for_theme(entry.get("text", ""))' in src      # and the answer loop applies it


def test_an_unknown_sender_s_storyboard_is_not_called_a_hand_s(mocks):
    url, mock = mocks[0]
    plan = dict(theme="Temple", chapters=[dict(items=["model:temple"])])
    mock.submit(dict(cmd="theme", op="set", plan=plan))                  # no sender named (a script)
    assert wait_for(lambda: (mock.live["theme"]["plan"] or {}).get("planner") == "unknown")
    mock.submit(dict(cmd="theme", op="set", plan=plan), "panel")
    assert wait_for(lambda: (mock.live["theme"]["plan"] or {}).get("planner") == "hand")
    assert ms.THEME_POLL_S == 0.25
    assert td.LIVE_OPS == frozenset(td.OPS) - {"plan", "set"}


# ---------------------------------------------------------------- the mock server
def test_the_mock_plans_starts_and_plays_a_theme(mocks):
    url, mock = mocks[0]
    assert mock.live["theme"] == dict(busy=False, error=None, plan=None, run=None, notes=[], model=False, rev=0)
    mock.submit(dict(cmd="theme", op="plan", theme="Temple of the ocean", chapters=3))
    assert wait_for(lambda: (mock.live["theme"]["plan"] or {}).get("theme") == "Temple of the ocean")
    plan = mock.live["theme"]["plan"]
    assert any(i["id"] == "model:temple" for ch in plan["chapters"] for i in ch["items"])
    mock.submit(dict(cmd="theme", op="start"))
    assert wait_for(lambda: mock.live["theme"]["run"] is not None and mock.live["showpilot"]["on"] is True)
    assert mock.live["showpilot"]["paused_by_operator"] is False        # a theme command is not the operator taking over
    mock.submit(dict(cmd="theme", op="stop"))
    assert wait_for(lambda: mock.live["theme"]["run"] is None)
    mock.submit(dict(cmd="theme", op="skip"))
    assert wait_for(lambda: any("no theme show is running" in e["error"] for e in mock.live["errors"]))


# ---------------------------------------------------------------- the MCP tool
def test_an_agent_plans_a_theme_without_the_live_grant_and_reads_the_storyboard(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks)
    res = call(hub, "stage_theme", {"action": "state"})
    assert not err(res) and "no storyboard" in text_of(res)
    res = call(hub, "stage_theme", {"action": "plan", "theme": "Temple of the ocean", "chapters": 3})
    assert not err(res), text_of(res)
    t = text_of(res)
    assert 'storyboard for "Temple of the ocean"' in t and "planner: rules" in t and "1." in t and "temple" in t.lower()
    assert cmds(mock, "theme")[-1] == dict(cmd="theme", op="plan", theme="Temple of the ocean", chapters=3)
    for action, extra in (("start", {}), ("record", {"seconds": 60}), ("skip", {}), ("stop", {}), ("hold", {}), ("release", {}), ("reorder", {"order": [1, 0]})):
        res = call(hub, "stage_theme", dict({"action": action}, **extra))
        assert err(res) and "live" in text_of(res), action
    assert mock.live["theme"]["run"] is None and mock.live["showpilot"]["on"] is False


def test_with_the_live_grant_an_agent_starts_steers_and_stops_the_theme_show(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks, live=("main",))
    assert err(call(hub, "stage_theme", {"action": "start"})) and "plan" in text_of(call(hub, "stage_theme", {"action": "start"}))
    call(hub, "stage_theme", {"action": "plan", "theme": "Temple of the ocean", "chapters": 3})
    res = call(hub, "stage_theme", {"action": "start"})
    assert not err(res), text_of(res)
    assert wait_for(lambda: mock.live["theme"]["run"] is not None and mock.live["showpilot"]["on"] is True)
    assert "chapter 1 of" in text_of(call(hub, "stage_theme", {"action": "state"}))
    assert not err(call(hub, "stage_theme", {"action": "hold"})) and wait_for(lambda: mock.live["theme"]["run"]["hold"] is True)
    assert not err(call(hub, "stage_theme", {"action": "release"})) and wait_for(lambda: mock.live["theme"]["run"]["hold"] is False)
    assert not err(call(hub, "stage_theme", {"action": "skip"}))
    assert cmds(mock, "theme")[-1] == dict(cmd="theme", op="skip", by=1)
    assert not err(call(hub, "stage_theme", {"action": "stop"})) and wait_for(lambda: mock.live["theme"]["run"] is None)


def test_an_agent_may_submit_its_own_storyboard_and_a_bad_one_is_refused_with_the_reason(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks)
    good = dict(theme="Lattice dreams", chapters=[dict(title="Open", style="calm", bars=8, items=["model:lattice"]),
                                                   dict(title="Close", style="flow", bars=8, items=["model:temple"])])
    res = call(hub, "stage_theme", {"action": "set", "plan": good})
    assert not err(res), text_of(res)
    assert "planner: agent" in text_of(res) and mock.live["theme"]["plan"]["chapters"][0]["title"] == "Open"
    res = call(hub, "stage_theme", {"action": "set", "plan": dict(good, chapters=[dict(items=["model:../../secret"])])})
    assert err(res) and "not in the library or the models" in text_of(res)
    assert mock.live["theme"]["plan"]["theme"] == "Lattice dreams"
    for bad in ({"action": "plan"}, {"action": "set"}, {"action": "reorder"}, {"action": "nope"}):
        assert err(call(make_hub(mocks, live=("main",)), "stage_theme", bad)), bad


def test_recording_a_themed_video_needs_the_live_grant_and_a_length(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks, live=("main",))
    call(hub, "stage_theme", {"action": "plan", "theme": "Temple of the ocean", "chapters": 3})
    assert err(call(hub, "stage_theme", {"action": "record"}))
    res = call(hub, "stage_theme", {"action": "record", "seconds": 60, "music": "Test tone, CC0"})
    assert not err(res), text_of(res)
    assert wait_for(lambda: mock.live["rec"]["active"] is True and mock.live["theme"]["run"] is not None)
    assert mock.live["theme"]["run"]["recording"] is True and "credits" in text_of(res)
