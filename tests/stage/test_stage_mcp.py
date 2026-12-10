"""stage/mcp_server.py: the MCP server over the Stage HTTP API, tested with the panel mock (stage/panel/dev_server.py)
as the Stage instances and the MCP SDK's in-memory client. No engine, no GL, no network beyond 127.0.0.1."""
import io
import json
import socket
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import mcp_server as ms  # noqa: E402
from stage.panel import dev_server  # noqa: E402

mcp = pytest.importorskip("mcp")
anyio = pytest.importorskip("anyio")
TOKEN = "test-token"


@pytest.fixture
def mocks():
    started = [dev_server.serve(0, TOKEN, quiet=True, monitors=True) for _ in range(2)]
    yield [(f"http://127.0.0.1:{h.server_address[1]}", m) for h, m, _ in started]
    for _, _, stop in started:
        stop()


def make_hub(mocks, live=(), safety=(), per_minute=ms.PER_MINUTE, fleets=None):
    stages = [ms.Stage(n, url, TOKEN, allow_live=n in live, allow_safety=n in safety, per_minute=per_minute)
              for n, (url, _) in zip(("main", "side"), mocks)]
    return ms.Hub(stages, fleets if fleets is not None else {"wall": ["main", "side"]})


def call(hub, name, args=None):
    """Call one tool through a real MCP client session (in memory). Returns the CallToolResult."""
    server = ms.build_server(hub)

    async def go():
        async with mcp.Client(server) as c:
            return await c.call_tool(name, args or {})
    return anyio.run(go)


def attr(obj, snake, camel):
    """SDK 2 names fields in snake_case, SDK 1 in camelCase."""
    return getattr(obj, snake) if hasattr(obj, snake) else getattr(obj, camel)


def err(res):
    return attr(res, "is_error", "isError")


def schema(tool):
    return attr(tool, "input_schema", "inputSchema")


def text_of(res):
    return "\n".join(getattr(c, "text", "") for c in res.content)


def wait_for(pred, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.03)
    return pred()


def cmds(mock, name):
    return [c for c in list(mock.log) if isinstance(c, dict) and c.get("cmd") == name]


# ------------------------------------------------------------------------------------------------ listing and schemas
def test_tools_are_listed_with_schemas_and_docs(mocks):
    server = ms.build_server(make_hub(mocks))

    async def go():
        async with mcp.Client(server) as c:
            tools = (await c.list_tools()).tools
            res = (await c.list_resources()).resources
            prompts = (await c.list_prompts()).prompts
            return tools, res, prompts
    tools, res, prompts = anyio.run(go)
    by = {t.name: t for t in tools}
    assert set(by) == set(ms.TOOLS)
    for t in tools:
        assert t.description and len(t.description) > 40, t.name
        assert schema(t).get("type") == "object", t.name
    assert schema(by["stage_set"])["properties"]["target"]["enum"] == ["next", "live"] or \
        "next" in json.dumps(schema(by["stage_set"])["properties"]["target"])
    assert "column" in schema(by["stage_cue"]).get("required", [])
    assert {str(r.uri) for r in res} >= {"entheoloom://stages", "entheoloom://manual"}
    assert {p.name for p in prompts} == {"copilot_set", "propose_next_scene"}


def test_stage_list_shows_up_down_and_fleets(mocks):
    hub = make_hub(mocks, live=("side",))
    out = text_of(call(hub, "stage_list"))
    assert "main" in out and "side" in out and "up," in out
    assert "preview only" in out and "live+preview" in out and "fleet wall: main, side" in out


# ------------------------------------------------------------------------------------------------ reading the room
def test_state_is_compact_text_with_palette_and_warnings(mocks):
    out = text_of(call(make_hub(mocks), "stage_state"))
    assert "bpm" in out and "bar" in out and "phrase" in out and "energy" in out
    assert "layer 0" in out and "palette: #" in out and "warnings:" in out
    assert "nothing is playing" in out
    assert len(out) < 3000


def test_state_json_feed_for_other_tools(mocks):
    d = json.loads(text_of(call(make_hub(mocks), "stage_state", {"format": "json"})))
    for k in ("bpm", "beat", "bar", "phrase", "energy", "sound", "palette", "layers", "warnings"):
        assert k in d, k
    assert d["palette"]["colors"][0]["hex"].startswith("#")


def test_state_warns_when_master_is_at_zero(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks)
    hub._send(hub.stage("main"), [{"cmd": "set", "path": "comp/master", "value": 0.0}])   # as the human would
    assert wait_for(lambda: mock.live.get("values", {}).get("comp/master") == 0.0)
    out = text_of(call(hub, "stage_state"))
    assert "master is at 0" in out


def test_look_returns_images(mocks):
    res = call(make_hub(mocks), "stage_look", {"which": "both"})
    assert not err(res)
    imgs = [c for c in res.content if getattr(c, "type", "") == "image"]
    assert len(imgs) == 2 and attr(imgs[0], 'mime_type', 'mimeType').startswith("image/") and imgs[0].data
    assert "OUTPUT" in text_of(res) and "PREVIEW" in text_of(res)


def test_look_waits_for_a_thumbnail_that_is_made_on_request(mocks):
    """A real Stage makes thumbnails only after someone asks, so the first request answers 404 and the next ones a picture."""
    hub = make_hub(mocks)
    real, n = hub._http, {"output": 0}

    def flaky(s, path, *a, **k):
        if path == "/monitor/output.jpg":
            n["output"] += 1
            if n["output"] <= 2:
                raise ms.StageError("stage main: /monitor/output.jpg answered 404 not found")
        return real(s, path, *a, **k)
    hub._http = flaky
    res = call(hub, "stage_look", {"which": "output"})
    assert not err(res) and n["output"] == 3
    assert [c for c in res.content if getattr(c, "type", "") == "image"]


def test_look_without_monitors_is_a_tool_error():
    h, m, stop = dev_server.serve(0, TOKEN, quiet=True, monitors=False)
    try:
        hub = ms.Hub([ms.Stage("solo", f"http://127.0.0.1:{h.server_address[1]}", TOKEN)])
        res = call(hub, "stage_look")
        assert err(res) and "no monitor pictures" in text_of(res)
    finally:
        stop()


def test_controls_reuse_the_assistant_manual(mocks):
    out = text_of(call(make_hub(mocks), "stage_controls", {"section": "effects", "filter": "kaleidoscope"}))
    assert "kaleidoscope" in out and "comp/master" in out
    out = text_of(call(make_hub(mocks), "stage_controls"))
    assert "layer/<i>/opacity" in out


def test_library_search(mocks):
    out = text_of(call(make_hub(mocks), "stage_library_search", {"tags": ["blue"]}))
    assert "ocean-waves" in out and "tunnel-gates" in out and "neon-city" not in out


# ------------------------------------------------------------------------------------------------ acting
def test_cue_lands_in_preview_not_live(mocks):
    url, mock = mocks[0]
    res = call(make_hub(mocks), "stage_cue", {"layer": 0, "column": 1})
    assert not err(res), text_of(res)
    out = text_of(res)
    assert "what changed" in out and "cued" in out and "PREVIEW" in out
    assert cmds(mock, "cue_cell") and not cmds(mock, "go")
    tr = mock.live["transport"]
    assert tr["cued"] == {"0": [0, 1]} and tr["playing"] == {}


def test_cue_whole_column_and_only(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks)
    assert not err(call(hub, "stage_cue", {"column": 2}))
    assert not err(call(hub, "stage_cue", {"column": 3, "layer": 1, "only": True}))
    assert cmds(mock, "cue_column")[0]["column"] == 2 and cmds(mock, "cue_only")[0]["layer"] == 1


def test_set_goes_to_next_by_default(mocks):
    url, mock = mocks[0]
    res = call(make_hub(mocks), "stage_set", {"path": "layer/0/opacity", "value": 0.4})
    assert not err(res), text_of(res)
    sent = cmds(mock, "set")[-1]
    assert sent["adjust"] == "next"
    assert "next layer/0/opacity: 1.0 -> 0.4" in text_of(res)


def test_set_refused_on_live_without_the_flag(mocks):
    url, mock = mocks[0]
    res = call(make_hub(mocks), "stage_set", {"path": "layer/0/opacity", "value": 0.4, "target": "live"})
    assert err(res) and "PREVIEW-only" in text_of(res)
    assert not cmds(mock, "set")
    res = call(make_hub(mocks, live=("main",)), "stage_set", {"path": "layer/0/opacity", "value": 0.4, "target": "live"})
    assert not err(res) and cmds(mock, "set")[-1]["adjust"] == "live"


def test_comp_paths_and_go_need_live(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks)
    assert err(call(hub, "stage_set", {"path": "comp/crossfade", "value": 0.5}))
    assert err(call(hub, "stage_go"))
    assert not cmds(mock, "go")
    hub = make_hub(mocks, live=("main",))
    assert not err(call(hub, "stage_cue", {"layer": 0, "column": 1}))
    res = call(hub, "stage_go", {"unit": "now"})
    assert not err(res) and "playing" in text_of(res)


def test_invalid_paths_master_and_forbidden_commands_refused(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks, live=("main",))
    for args in ({"path": "layer/0/nonsense", "value": 1}, {"path": "comp/master", "value": 0}, {"path": "../x", "value": 1}):
        res = call(hub, "stage_set", args)
        assert err(res), args
    for c in ({"cmd": "show_load", "name": "x"}, {"cmd": "settings"}, {"cmd": "blackout", "op": "on"},
              {"cmd": "osc_settings"}, {"cmd": "rec", "op": "start"}, {"cmd": "nope"}):
        res = call(hub, "stage_command", {"commands": [c]})
        assert err(res), c
    assert not cmds(mock, "set") and not cmds(mock, "show_load") and not cmds(mock, "blackout")


def test_command_tool_sends_allowlisted_edits_to_next(mocks):
    url, mock = mocks[0]
    res = call(make_hub(mocks), "stage_command", {"commands": [{"cmd": "fx_add", "target": "layer/0", "type": "kaleidoscope"}]})
    assert not err(res), text_of(res)
    assert cmds(mock, "fx_add")[-1]["adjust"] == "next"


def test_showpilot_start_needs_live_stop_always_allowed(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks)
    assert err(call(hub, "stage_showpilot", {"action": "start", "style": "calm"}))
    assert not err(call(hub, "stage_showpilot", {"action": "stop"}))
    hub = make_hub(mocks, live=("main",))
    res = call(hub, "stage_showpilot", {"action": "start", "style": "calm"})
    assert not err(res), text_of(res)
    assert wait_for(lambda: mock.live["showpilot"]["on"] is True)


def test_safety_gate(mocks):
    url, mock = mocks[0]
    res = call(make_hub(mocks), "stage_safety", {"action": "blackout_on"})
    assert err(res) and "belong to the human" in text_of(res)
    assert not cmds(mock, "blackout")
    res = call(make_hub(mocks, safety=("main",)), "stage_safety", {"action": "blackout_on"})
    assert not err(res), text_of(res)
    assert cmds(mock, "blackout")[-1] == {"cmd": "blackout", "op": "on"}
    assert wait_for(lambda: mock.live["safety"]["blackout"] is True)


def test_rate_limit_per_stage(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks, per_minute=3)
    for col in range(3):
        assert not err(call(hub, "stage_cue", {"layer": 0, "column": col}))
    res = call(hub, "stage_cue", {"layer": 0, "column": 4})
    assert err(res) and "rate limit" in text_of(res)
    assert not err(call(hub, "stage_cue", {"stage": "side", "layer": 0, "column": 4}))    # per stage


def test_unreachable_stage_is_a_tool_error():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()                                     # nothing listens there now
    hub = ms.Hub([ms.Stage("gone", f"http://127.0.0.1:{port}", TOKEN)], timeout_s=1.0)
    res = call(hub, "stage_state")
    assert err(res) and "unreachable" in text_of(res)
    assert "DOWN" in text_of(call(hub, "stage_list"))


def test_wrong_token_is_reported(mocks):
    hub = ms.Hub([ms.Stage("main", mocks[0][0], "wrong")])
    res = call(hub, "stage_state")
    assert err(res) and "token" in text_of(res)


# ------------------------------------------------------------------------------------------------ fleets
def test_broadcast_cue_to_a_fleet(mocks):
    res = call(make_hub(mocks), "stage_broadcast", {"action": "cue", "targets": ["wall"], "column": 2})
    assert not err(res), text_of(res)
    for _, mock in mocks:
        assert cmds(mock, "cue_column")[-1]["column"] == 2


def test_broadcast_set_with_spread_and_mirror(mocks):
    res = call(make_hub(mocks), "stage_broadcast", {"action": "set", "targets": ["main", "side"], "path": "clip/0/0/0/x",
                                                   "value": 0.5, "mirror": True})
    assert not err(res), text_of(res)
    assert cmds(mocks[0][1], "set")[-1]["value"] == 0.5 and cmds(mocks[1][1], "set")[-1]["value"] == -0.5
    call(make_hub(mocks), "stage_broadcast", {"action": "set", "path": "layer/0/opacity", "value": 0.2, "spread": 0.3})
    assert cmds(mocks[1][1], "set")[-1]["value"] == pytest.approx(0.5)


def test_broadcast_go_staggered_by_beats(mocks):
    hub = make_hub(mocks, live=("main", "side"))
    t0 = time.monotonic()
    res = call(hub, "stage_broadcast", {"action": "go", "targets": ["wall"], "unit": "now", "stagger_beats": 1})
    assert not err(res), text_of(res)
    assert cmds(mocks[0][1], "go")
    assert "scheduled" in text_of(res)
    assert wait_for(lambda: cmds(mocks[1][1], "go"), timeout=3.0)
    assert time.monotonic() - t0 >= 0.4                          # one beat at 120 bpm is 0.5 s
    hub.close()


def test_broadcast_sends_nothing_if_any_stage_refuses(mocks):
    hub = make_hub(mocks, live=("main",))                        # side is preview only
    res = call(hub, "stage_broadcast", {"action": "go", "targets": ["all"]})
    assert err(res) and "nothing was sent" in text_of(res) and "side" in text_of(res)
    assert not cmds(mocks[0][1], "go")


def test_unknown_fleet_or_stage(mocks):
    res = call(make_hub(mocks), "stage_broadcast", {"action": "cue", "targets": ["nowhere"], "column": 0})
    assert err(res) and "no stage or fleet" in text_of(res)
    with pytest.raises(ValueError):
        make_hub(mocks, fleets={"x": ["main", "missing"]})


# ------------------------------------------------------------------------------------------------ pieces
def test_palette_extraction_finds_dominant_colours():
    from PIL import Image
    im = Image.new("RGB", (40, 20), (255, 0, 0))
    im.paste((0, 0, 255), (0, 0, 10, 20))                     # a quarter blue, three quarters red
    buf = io.BytesIO()
    im.save(buf, "PNG")
    p = ms.palette_from_image(buf.getvalue(), n=4)
    hexes = [c["hex"] for c in p["colors"]]
    assert hexes[0] == "#ff0000" and "#0000ff" in hexes
    assert p["colors"][0]["share"] == pytest.approx(0.75, abs=0.02)
    assert p["warmth"] > 0
    assert ms.palette_from_image(b"not an image") is None


def test_stage_specs_config_and_local_discovery(tmp_path):
    s = ms.parse_stage_spec("main=http://127.0.0.1:9999#abc!live")
    assert (s.name, s.url, s.token, s.allow_live, s.allow_safety) == ("main", "http://127.0.0.1:9999", "abc", True, False)
    with pytest.raises(ValueError):
        ms.parse_stage_spec("main=ftp://x")
    with pytest.raises(ValueError):
        ms.parse_stage_spec("main=http://h:1#t!root")
    (tmp_path / ms.RUN_FILE).write_text(json.dumps(dict(pid=1, port=9123, host="0.0.0.0")), encoding="utf-8")
    loc = ms.discover_local(tmp_path, "tok")
    assert loc.url == "http://127.0.0.1:9123" and loc.token == "tok"
    assert ms.discover_local(tmp_path / "none", "tok") is None
    cfg = tmp_path / "stages.json"
    cfg.write_text(json.dumps(dict(stages=[dict(name="a", url="http://127.0.0.1:1", token="t"),
                                           dict(name="b", url="http://127.0.0.1:2", token="t", allow_safety=True)],
                                   fleets={"pair": ["a", "b"]})), encoding="utf-8")
    hub, a = ms.make_hub(["--config", str(cfg), "--stage", "c=http://127.0.0.1:3#t", "--fleet", "trio=a,b,c",
                          "--allow-live", "c"], environ={})
    assert list(hub.stages) == ["a", "b", "c"] and hub.fleets["trio"] == ["a", "b", "c"]
    assert hub.stages["c"].allow_live and hub.stages["b"].allow_safety and not hub.stages["a"].allow_live
    hub, a = ms.make_hub([], environ={ms.STAGES_ENV: "x=http://127.0.0.1:4#t;y=http://127.0.0.1:5#t"})
    assert list(hub.stages) == ["x", "y"]


def test_cli_has_mcp_command():
    from entheoloom import cli
    assert "mcp" in cli.COMMANDS


# ------------------------------------------------------------------------------------------------ docs
def test_agents_doc_and_hermes_skill_name_every_tool():
    docs = [ROOT / "release" / "entheoloom" / "docs" / "AGENTS.md", ROOT / "integrations" / "hermes" / "entheoloom-copilot" / "SKILL.md"]
    for p in docs:
        text = p.read_text(encoding="utf-8")
        for t in ms.TOOLS:
            assert t in text, (p.name, t)
    skill = docs[1].read_text(encoding="utf-8")
    assert skill.startswith("---\nname: ") and "\ndescription: " in skill.split("---")[1]
    assert "hermes mcp add entheoloom" in (ROOT / "integrations" / "hermes" / "README.md").read_text(encoding="utf-8")
    assert "agy mcp add" in (ROOT / "integrations" / "agy" / "README.md").read_text(encoding="utf-8")
    export = (ROOT / "tools" / "export_entheoloom.py").read_text(encoding="utf-8")
    assert '"integrations"' in export
