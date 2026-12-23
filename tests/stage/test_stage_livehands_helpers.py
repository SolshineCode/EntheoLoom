"""Live hands and the AI helpers: the built-in Assistant with both of its tools (Claude Code and Antigravity, with fake replies), and an agent through the MCP server. No AI is called."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage_assistant import FakePty, agy_backend, make, rig, wait_for as answered  # noqa: E402,F401  (rig is a fixture)

from stage import assistant as sa, assistant_backends as sb  # noqa: E402
from stage.livehands import desk as D, gesture as G  # noqa: E402

FIST = dict(cmd="livehands", trigger=dict(gesture="fist", do="next"))


def reply(*commands, mode="suggest"):
    return dict(mode=mode, say="Your fist starts the next column.", steps=[], commands=list(commands), highlight=[])


CLAUDE = """import json, os, sys
sys.stdin.read()
print(json.dumps(dict(type="result", subtype="success", is_error=False, result=open(os.environ["FAKE_ANSWER"], encoding="utf-8").read())))
"""


def claude(tmp_path, monkeypatch, answer):
    (tmp_path / "answer.json").write_text(json.dumps(answer), "utf-8")
    (tmp_path / "claude.py").write_text(CLAUDE, "utf-8")
    monkeypatch.setenv("FAKE_ANSWER", str(tmp_path / "answer.json"))
    return sb.ClaudeCodeBackend(tmp_path / "s", command=[sys.executable, str(tmp_path / "claude.py")])


def agy(tmp_path, monkeypatch, answer):
    monkeypatch.setattr(sb.AntigravityBackend, "available", lambda self: True)
    return agy_backend(tmp_path, FakePty([json.dumps(dict(conversation_id="c", status="SUCCESS", response="", structured_output=answer, num_turns=1)) + "\r\n"]))[0]


def ask(a, text):
    return answered(a, a.ask(text, mode="suggest"), secs=60.0)


@pytest.mark.parametrize("tool", [claude, agy])
def test_both_helpers_can_set_a_gesture_when_asked_and_only_then(rig, tmp_path, monkeypatch, tool):  # noqa: F811
    bad = [dict(cmd="livehands", on=True), dict(cmd="livehands", smoothing=0.1), dict(cmd="livehands", trigger=dict(gesture="wave", do="next")), dict(cmd="livehands", camera=0)]
    a, _ = make(rig, tool(tmp_path, monkeypatch, reply(FIST, *bad)))
    e = ask(a, "when I make a fist, go to the next column")
    said = [(c["cmd"], c["status"], c["reason"]) for c in e["commands"]]
    want = dict(cmd="livehands", trigger=dict(gesture="fist", hand="any", do="next"))
    assert said[0][0] == want and said[0][1] == "pending", said
    assert [s for _, s, _ in said[1:]] == ["rejected"] * 4 and any("only a person" in r for _, _, r in said)
    a, _ = make(rig, tool(tmp_path, monkeypatch, reply(FIST)))
    e = ask(a, "make it more colourful")
    assert e["commands"][0]["status"] == "rejected" and "hands or gestures" in e["commands"][0]["reason"]
    a, _ = make(rig, tool(tmp_path, monkeypatch, reply(dict(cmd="livehands", ask=True))))
    assert ask(a, "let us try something")["commands"][0]["status"] == "pending"      # to ask for the camera is always allowed


@pytest.mark.parametrize("text,yes", [("when I show gyan mudra cast", True), ("let my hands move the hands on the wall", True), ("open palm starts the next scene", True), ("use gestures", True),
                                      ("fly it by hand", False), ("hands-on flying please", False), ("a handful of loops", False), ("on the other hand, slower", False)])
def test_what_counts_as_asking(text, yes):
    assert sa.asks_for_hands(text) is yes


def test_the_state_says_what_the_hands_do_in_words(rig):  # noqa: F811
    p = D.without("x")
    assert sa._hands_line(dict(livehands=p)) == [] and sa._hands_line({}) == []
    p.update(available=True, on=True, mode="follow", person_has_hands=True, hands=dict(left=dict(seen=False), right=dict(seen=True, gesture="fist", height=0.4, speed=0.1)),
             triggers=[dict(gesture="fist", hand="any", says="column 3")], moves=["wave"])
    line = sa._hands_line(dict(livehands=p))[0]
    assert "right fist, height 0.4" in line and "leave mode, mudra and play alone" in line and "fist (any) column 3" in line and "wave" in line


# ------------------------------------------------------------------ MCP

pytest.importorskip("mcp")
from test_stage_mcp import call, cmds, err, make_hub, mocks, text_of, wait_for as _wait_for  # noqa: E402,F401  (mocks is a fixture)


def wait_for(fn, timeout=10.0):                                       # the mock answers late on a busy computer
    return _wait_for(fn, timeout)


def person(mock, **c):
    mock.submit(dict(cmd="livehands", **c))


def test_an_agent_reads_words_and_may_ask_on_any_stage(mocks):  # noqa: F811
    hub, (_, mock) = make_hub(mocks), mocks[0]
    out = text_of(call(hub, "stage_hands", {"action": "state"}))
    assert "only a person switches it on" in out and "gestures that do something: none" in out
    assert not err(call(hub, "stage_hands", {"action": "ask"}))
    assert wait_for(lambda: (mock.live["livehands"]["asked"] or {}).get("by") == "agent") and not mock.live["livehands"]["on"]
    for args in ({"action": "mode", "mode": "free"}, {"action": "gesture", "gesture": "fist", "do": "next"}, {"action": "mudra", "mudra": "gyan"}, {"action": "off"}, {"action": "stop"}):
        res = call(hub, "stage_hands", args)
        assert err(res) and "PREVIEW-only" in text_of(res), args
    person(mock, on=True)
    assert wait_for(lambda: mock.live["livehands"]["hands"]["right"]["seen"])
    out = text_of(call(hub, "stage_hands", {"action": "state"}))
    assert "right hand: " in out and "fingers thumb" in out and "A PERSON'S HANDS MOVE" in out and "[[" not in out
    d = json.loads(text_of(call(hub, "stage_state", {"format": "json"})))
    assert d["hands"]["camera_on"] is True and d["hands"]["person_has_hands"] is True


def test_an_agent_on_a_live_stage_sets_records_and_replays_but_the_person_goes_first(mocks):  # noqa: F811
    hub, (_, mock) = make_hub(mocks, live=("main",)), mocks[0]
    lh = lambda: mock.live["livehands"]
    assert not err(call(hub, "stage_hands", {"action": "gesture", "gesture": "push", "hand": "right", "do": "column", "column": 1, "transition": "dive"}))
    assert cmds(mock, "livehands")[-1] == dict(cmd="livehands", trigger=dict(gesture="push", hand="right", do="column", column=1, transition="dive"))
    assert wait_for(lambda: [t["says"] for t in lh()["triggers"]] == ["column 2 with dive"])
    assert not err(call(hub, "stage_hands", {"action": "mudra", "mudra": "gyan"})) and wait_for(lambda: lh()["mudra"] == "gyan")
    assert err(call(hub, "stage_hands", {"action": "record", "name": "wave"})) or not lh()["recording"]      # no camera, no recording
    person(mock, on=True)
    assert wait_for(lambda: lh()["person_has_hands"])
    call(hub, "stage_hands", {"action": "mode", "mode": "free"})
    assert wait_for(lambda: any("go first" in e["error"] for e in mock.live["errors"])) and lh()["mode"] == "follow"
    assert not err(call(hub, "stage_hands", {"action": "record", "name": "wave"})) and wait_for(lambda: (lh()["recording"] or {}).get("seconds", 0) > 0.8)
    assert not err(call(hub, "stage_hands", {"action": "stop_record"})) and wait_for(lambda: lh()["moves"] == ["wave"])
    person(mock, on=False)
    assert wait_for(lambda: not lh()["on"])
    assert not err(call(hub, "stage_hands", {"action": "play", "name": "wave"})) and wait_for(lambda: lh()["playing"] == "wave")
    assert not err(call(hub, "stage_hands", {"action": "stop"})) and wait_for(lambda: lh()["playing"] is None and lh()["mudra"] is None)


def test_the_tool_and_the_command_refuse_the_camera_and_nonsense(mocks):  # noqa: F811
    hub, (_, mock) = make_hub(mocks, live=("main",)), mocks[0]
    for args in ({"action": "mode"}, {"action": "gesture", "gesture": "fist"}, {"action": "play"}, {"action": "gesture", "gesture": "wave", "do": "next"}, {"action": "on"},
                 {"action": "gesture", "gesture": "fist", "do": "column"}):
        assert err(call(hub, "stage_hands", args)), args
    for c in (dict(on=True), dict(camera=1), dict(reach=1.0), dict(delete="wave")):
        assert err(call(hub, "stage_command", {"commands": [dict(cmd="livehands", **c)], "target": "live"})), c
    assert not cmds(mock, "livehands")


def test_the_tool_says_all_an_agent_needs(mocks):  # noqa: F811
    import anyio
    import mcp
    from stage import mcp_server as ms
    server = ms.build_server(make_hub(mocks))

    async def go():
        async with mcp.Client(server) as c:
            return next(t for t in (await c.list_tools()).tools if t.name == "stage_hands")
    t = anyio.run(go)
    text = t.description + json.dumps(getattr(t, "input_schema", None) or t.inputSchema)
    for word in (*G.GESTURES, *G.WORDS.values(), "cannot switch the camera on", "never get a picture", "do not retry", "room_hands", "free", "follow"):
        assert word in text, word
    assert len(t.description) < 2200
