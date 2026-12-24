"""The picture check in the engine, the server's door to its pictures, the assistant, an agent through MCP, and the panel."""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage_engine import env, errors, run  # noqa: E402,F401  (env is a fixture)

from stage import assistant as sa  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RED = [dict(name="fits", title="Map fits", state="stop", words="The picture lies 26 projector pixels too far right.", numbers=dict(typical=26.0))]


def test_the_result_is_in_the_live_packet_and_nothing_starts_by_itself(env):  # noqa: F811
    run(env, 400)
    p = env.live()["picture"]
    assert p["state"] == "none" and p["running"] is None and not p["auto"] and not p["allowed"] and p["lights"] == [] and errors(env) == []


def test_who_sent_it_decides_and_the_choice_is_remembered(env):  # noqa: F811
    env.submit(dict(cmd="check_picture"), source="mcp")
    run(env)
    assert "switched on by a person" in errors(env)[-1]["error"]
    env.submit(dict(cmd="check_picture", do="ask"), source="mcp")
    run(env)
    assert env.live()["picture"]["asked"]
    env.submit(dict(cmd="check_picture", do="auto", on=True), source="panel")
    run(env)
    assert env.live()["picture"]["auto"] and env.settings.get("picture_check")["auto"] is True


def test_while_it_is_red_the_pilots_start_no_mapping_scene_and_a_person_does(env):  # noqa: F811
    env.picture.lights = RED
    look = dict(cmd="room_go", look=dict(room_on=1, room_kind=2))
    env.submit(look, source="showpilot")
    run(env)
    assert "no new mapping scene now" in errors(env)[-1]["error"] and not env.transport._pending
    env.submit(dict(cmd="set", path="comp/room_on", value=0), source="showpilot")      # switching it off is always right
    n = len(errors(env))
    env.submit(look, source="panel")
    run(env)
    assert len(errors(env)) == n
    env.submit(dict(cmd="check_picture", do="anyway", on=True), source="panel")
    env.submit(look, source="showpilot")
    run(env)
    assert len(errors(env)) == n


def test_the_assistant_reads_it_and_may_only_ask_or_run():
    line = sa._picture_line(dict(picture=dict(lights=RED, ago=130, holds="red")))
    assert "26 projector pixels" in line[0] and "2 min ago" in line[0] and "no mapping scene" in line[0] and sa._picture_line({}) == []
    assert sa.check_command(dict(cmd="check_picture", do="ask"))["do"] == "ask"
    for do in ("fix", "aim", "allow", "auto", "anyway"):
        with pytest.raises(Exception):
            sa.check_command(dict(cmd="check_picture", do=do))


def test_an_agent_through_mcp_gets_words_and_never_a_picture():
    pytest.importorskip("mcp")
    from stage.mcp_server import Hub
    p = dict(lights=RED, ago=60, old=False, running=None, can_fix=True, holds="red", allowed=False)
    s = type("S", (), dict(name="main"))
    out = Hub._check_text(s, p)
    assert "Map fits: STOP" in out and "a person presses Fix it" in out and "action ask" in out


def test_the_pictures_are_for_the_panel_on_this_computer():
    text = (ROOT / "stage" / "server.py").read_text("utf-8")
    body = text[text.index("def r_check_picture"):text.index("# ---- projection mapping (stage.mapping): the full surface set")]
    assert "X-Agent" in body and "127.0.0.1" in body and "no-store" in body and "403" in body


def test_the_panel_says_every_state_with_a_sign_and_a_word():
    js = (ROOT / "stage" / "panel" / "picture_check.js").read_text("utf-8")
    for name in ("SIGN", "WORD"):
        assert set(re.findall(r"(\w+): '", re.search(name + r" = \{(.*?)\}", js).group(1))) == {"good", "look", "stop", "none"}
