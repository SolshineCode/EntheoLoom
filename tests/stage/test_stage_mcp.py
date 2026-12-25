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


def test_an_agent_may_cue_a_wall_look_and_start_one_only_on_a_live_stage(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks)
    assert err(call(hub, "stage_command", {"commands": [{"cmd": "wall_look", "name": "eye"}]})) and not cmds(mock, "wall_look")
    assert not err(call(hub, "stage_command", {"commands": [{"cmd": "cue_look", "name": "eye"}]}))
    assert wait_for(lambda: mock.transport.state()["cued_look"] == "eye") and mock.comp.bank.base("room_on") == 0
    assert not err(call(make_hub(mocks, live=("main",)), "stage_command", {"commands": [{"cmd": "wall_look", "name": "eye"}]}))
    assert wait_for(lambda: mock.comp.bank.base("room_on") == 1)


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
    live = make_hub(mocks, live=("main", "side"))            # a clip that is not playing has no NEXT copy: the edit is a live one
    res = call(live, "stage_broadcast", {"action": "set", "targets": ["main", "side"], "path": "clip/0/0/0/x",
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
def public_docs():
    """The public docs folder: release/entheoloom/docs here, docs/ in the published tree (tools/export_entheoloom.py)."""
    here = ROOT / "release" / "entheoloom" / "docs"
    return here if here.is_dir() else ROOT / "docs"


def test_agents_doc_and_hermes_skill_name_every_tool():
    docs = [public_docs() / "AGENTS.md", ROOT / "integrations" / "hermes" / "entheoloom-copilot" / "SKILL.md"]
    for p in docs:
        text = p.read_text(encoding="utf-8")
        for t in ms.TOOLS:
            assert t in text, (p.name, t)
    skill = docs[1].read_text(encoding="utf-8")
    assert skill.startswith("---\nname: ") and "\ndescription: " in skill.split("---")[1]
    assert "hermes mcp add entheoloom" in (ROOT / "integrations" / "hermes" / "README.md").read_text(encoding="utf-8")
    assert "agy mcp add" in (ROOT / "integrations" / "agy" / "README.md").read_text(encoding="utf-8")
    export = ROOT / "tools" / "export_entheoloom.py"                 # not in the published tree
    assert not export.is_file() or '"integrations"' in export.read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------------------ review 2026-12-10
def tool_err(hub, name, args):
    res = call(hub, name, args)
    assert err(res), text_of(res)
    return text_of(res)


def test_camera_source_needs_the_camera_grant(mocks):
    url, mock = mocks[0]
    cam = {"cmd": "slot_from_source", "deck": 0, "layer": 0, "column": 7, "source_id": "live:camera:0"}
    assert "camera" in tool_err(make_hub(mocks), "stage_command", {"commands": [cam]})          # preview only: never
    hub = make_hub(mocks, live=("main",))                                                        # live, but no camera grant
    assert "camera" in tool_err(hub, "stage_command", {"commands": [cam], "target": "live"})
    assert not cmds(mock, "slot_from_source") and mock.camera_probes == 0
    for sid, why in (("live:spout:Nobody Sends This", "lists"), ("live:spout:Warming Up", "not usable")):
        out = tool_err(hub, "stage_command", {"commands": [dict(cam, source_id=sid)], "target": "live"})
        assert why in out, out
    assert not cmds(mock, "slot_from_source")
    res = call(hub, "stage_command", {"commands": [dict(cam, source_id="live:spout:Generative Engine")], "target": "live"})
    assert not err(res), text_of(res)
    hub.stages["main"].allow_camera = True
    res = call(hub, "stage_command", {"commands": [cam], "target": "live"})
    assert not err(res), text_of(res)
    assert cmds(mock, "slot_from_source")[-1]["source_id"] == "live:camera:0"


def test_cueing_a_cell_that_holds_a_camera_needs_the_camera_grant(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks, live=("main",))
    hub.stages["main"].allow_camera = True
    cam = {"cmd": "slot_from_source", "deck": 0, "layer": 0, "column": 7, "source_id": "live:camera:0"}
    assert not err(call(hub, "stage_command", {"commands": [cam], "target": "live"}))             # the human's camera cell
    assert wait_for(lambda: any(c[:2] == [0, 7] for c in mock.pilot_state()["cells"]))
    plain = make_hub(mocks)
    for args in ({"column": 7, "layer": 0}, {"column": 7}, {"column": 7, "layer": 0, "only": True}):
        assert "camera" in tool_err(plain, "stage_cue", args)
    assert not cmds(mock, "cue_cell") and not cmds(mock, "cue_column") and not cmds(mock, "cue_only")
    assert not err(call(hub, "stage_cue", {"column": 7, "layer": 0}))


def test_the_camera_flag_in_specs_config_and_options(tmp_path):
    s = ms.parse_stage_spec("main=http://127.0.0.1:9999#abc!live!camera")
    assert s.allow_camera and s.allow_live and s.public()["allow_camera"] is True
    assert not ms.parse_stage_spec("main=http://127.0.0.1:9999#abc!live").allow_camera
    cfg = tmp_path / "stages.json"
    cfg.write_text(json.dumps(dict(stages=[dict(name="a", url="http://127.0.0.1:1", token="t", allow_camera=True),
                                           dict(name="b", url="http://127.0.0.1:2", token="t")])), encoding="utf-8")
    hub, _ = ms.make_hub(["--config", str(cfg)], environ={})
    assert hub.stages["a"].allow_camera and not hub.stages["b"].allow_camera
    hub, _ = ms.make_hub(["--config", str(cfg), "--allow-camera", "b"], environ={})
    assert hub.stages["b"].allow_camera


def test_preview_only_cannot_cancel_discard_or_change_decks(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks)
    for c in ({"cmd": "cancel"}, {"cmd": "adjust_discard"}, {"cmd": "deck_select", "deck": 0},
              {"cmd": "deck_rename", "deck": 0, "name": "mine"}, {"cmd": "undo"}):
        assert "PREVIEW-only" in tool_err(hub, "stage_command", {"commands": [c]}), c
        assert not cmds(mock, c["cmd"]), c
    assert not err(call(hub, "stage_command", {"commands": [{"cmd": "uncue", "layer": 0}]}))     # its own cue it may drop
    live = make_hub(mocks, live=("main",))
    assert not err(call(live, "stage_command", {"commands": [{"cmd": "cancel"}]}))
    assert cmds(mock, "cancel")


def test_preview_only_cannot_edit_a_cell_that_is_not_playing(mocks):
    """The engine applies such an edit to the show at once (there is no NEXT copy of a clip that is not on the output)."""
    url, mock = mocks[0]
    hub = make_hub(mocks)
    cell = dict(deck=0, layer=0, column=1)
    clip_id = mock.pilot_state()["cells"][0][2]
    for c in (dict(cmd="slot_clear", **cell), dict(cmd="slot_from_library", clip_id=clip_id, **cell),
              dict(cmd="slot_from_generator", generator="solid", **cell), dict(cmd="slot_opts", name="x", **cell),
              dict(cmd="set", path="clip/0/0/1/x", value=0.3), dict(cmd="fx_add", target="clip/0/0/1", type="kaleidoscope"),
              dict(cmd="driver_add", path="clip/0/0/1/x", spec=dict(kind="lfo"))):
        out = tool_err(hub, "stage_command", {"commands": [c]})
        assert "PREVIEW-only" in out and "not playing" in out, (c, out)
        assert not cmds(mock, c["cmd"]), c
    assert "PREVIEW-only" in tool_err(hub, "stage_cue", {"column": 1, "layer": 0, "clip_id": clip_id})
    assert not cmds(mock, "cue_cell")
    live = make_hub(mocks, live=("main",))
    assert not err(call(live, "stage_cue", {"column": 1, "layer": 0}))
    assert not err(call(live, "stage_go", {"unit": "now"}))
    assert wait_for(lambda: mock.live["transport"]["playing"].get("0", {}).get("cell") == [0, 1])
    res = call(hub, "stage_set", {"path": "clip/0/0/1/x", "value": 0.3})                          # playing: a true NEXT edit
    assert not err(res), text_of(res)
    assert cmds(mock, "set")[-1]["adjust"] == "next"


def test_showpilot_off_carries_no_other_fields(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks)
    c = hub.prepare(hub.stages["main"], dict(cmd="showpilot", on=False, style="peak", scene_bars=4, resume_after_bars=8))
    assert c == dict(cmd="showpilot", on=False)
    assert hub.prepare(hub.stages["main"], dict(cmd="autopilot", on=False)) == dict(cmd="autopilot", on=False)


def test_local_token_may_start_with_a_dash_and_local_needs_a_token(tmp_path):
    (tmp_path / ms.RUN_FILE).write_text(json.dumps(dict(pid=1, port=9123, host="127.0.0.1")), encoding="utf-8")
    hub, _ = ms.make_hub(["--local", "--token", "-abc_DEF-1", "--state", str(tmp_path)], environ={})
    assert hub.stages["local"].token == "-abc_DEF-1"
    hub, _ = ms.make_hub(["--local", "--token=-x", "--state", str(tmp_path)], environ={})
    assert hub.stages["local"].token == "-x"
    hub, _ = ms.make_hub(["--local", "--state", str(tmp_path)], environ={ms.TOKEN_ENV: "-fromenv"})
    assert hub.stages["local"].token == "-fromenv"
    with pytest.raises(ValueError, match="token"):
        ms.make_hub(["--local", "--state", str(tmp_path)], environ={})


def test_broadcast_reports_a_staggered_send_that_failed(mocks):
    hub = make_hub(mocks, live=("main", "side"))
    side = hub.stages["side"]
    res = call(hub, "stage_broadcast", {"action": "go", "targets": ["wall"], "unit": "now", "stagger_beats": 0.25})
    assert not err(res), text_of(res)
    assert "delays the send" in text_of(res)
    side.url = "http://127.0.0.1:9"                                                              # gone before its turn
    assert wait_for(lambda: hub._late, timeout=3.0)
    out = text_of(call(hub, "stage_list"))
    assert "side" in out and "FAILED" in out and "stagger" in out
    assert "FAILED" not in text_of(call(hub, "stage_list"))                                      # reported once
    hub.close()


def test_broadcast_checks_every_rate_limit_before_the_first_send(mocks):
    hub = make_hub(mocks, per_minute=1)
    assert not err(call(hub, "stage_cue", {"stage": "side", "column": 0, "layer": 0}))            # side has used its budget
    out = tool_err(hub, "stage_broadcast", {"action": "cue", "targets": ["wall"], "column": 2})
    assert "nothing was sent" in out and "rate limit" in out
    assert not cmds(mocks[0][1], "cue_column")


def test_staggered_go_on_a_bar_only_delays_the_send(mocks):
    """Pins what stagger does: the second stage gets the same `go unit=bar` later; where it lands is that stage's own bar line."""
    hub = make_hub(mocks, live=("main", "side"))
    res = call(hub, "stage_broadcast", {"action": "go", "targets": ["wall"], "unit": "bar", "stagger_beats": 0.25})
    assert not err(res), text_of(res)
    assert not cmds(mocks[1][1], "go")
    assert wait_for(lambda: cmds(mocks[1][1], "go"), timeout=3.0)
    assert cmds(mocks[1][1], "go")[-1]["unit"] == "bar" and cmds(mocks[0][1], "go")[-1]["unit"] == "bar"
    hub.close()


# ---- streamable HTTP: a bearer token, loopback unless asked, the SDK's Host / Origin checks
def asgi(app, headers, path="/mcp", method="POST"):
    """One request through an ASGI app; returns (status, body)."""
    sent = []

    async def go():
        async def receive():
            return dict(type="http.request", body=b"{}", more_body=False)

        async def send(m):
            sent.append(m)
        scope = dict(type="http", asgi=dict(version="3.0"), http_version="1.1", method=method, scheme="http", path=path,
                     raw_path=path.encode(), query_string=b"", root_path="", server=("127.0.0.1", 8790), client=("127.0.0.1", 5),
                     headers=[(k.lower().encode(), v.encode()) for k, v in headers.items()])
        await app(scope, receive, send)
    anyio.run(go)
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    return status, b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")


def test_http_gate_needs_the_bearer_token():
    seen = []

    async def inner(scope, receive, send):
        seen.append(scope["path"])
        await send(dict(type="http.response.start", status=200, headers=[]))
        await send(dict(type="http.response.body", body=b"ok"))
    gate = ms.BearerGate(inner, "s3cret")
    for h in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "s3cret"}, {"Authorization": "Basic s3cret"},
              {"X-Token": "s3cret"}):
        status, body = asgi(gate, h)
        assert status == 401 and b"s3cret" not in body, h
    assert seen == []
    assert asgi(gate, {"Authorization": "Bearer s3cret"}) == (200, b"ok") and seen == ["/mcp"]
    with pytest.raises(ValueError):
        ms.BearerGate(inner, "")


def test_http_plan_token_and_host_rules():
    def plan(*argv, env=None):
        ap_hub, a = ms.make_hub(["--stage", "m=http://127.0.0.1:1#t", *argv], environ=env or {})
        return ms.http_plan(a, env or {})
    p = plan("--http", "8790")
    assert p["host"] == "127.0.0.1" and p["port"] == 8790 and p["generated"] and len(p["token"]) >= 24
    assert plan("--http", "8790")["token"] != p["token"]
    p = plan("--http", "8790", "--http-token", "-mine-mine-mine-mine")
    assert p["token"] == "-mine-mine-mine-mine" and not p["generated"]
    assert plan("--http", "8790", env={ms.HTTP_TOKEN_ENV: "from-the-environment"})["token"] == "from-the-environment"
    for host in ("0.0.0.0", "192.168.1.20", "::"):
        with pytest.raises(ValueError, match="allow-remote"):
            plan("--http", "8790", "--host", host)
    p = plan("--http", "8790", "--host", "192.168.1.20", "--allow-remote")
    assert p["host"] == "192.168.1.20" and "192.168.1.20:*" in p["hosts"] and "127.0.0.1:*" in p["hosts"]
    assert all(o.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]")) for o in p["origins"])
    with pytest.raises(ValueError):
        plan("--http", "8790", "--http-token", "short")


def statuses(app, requests, body=b"{}"):
    """The status line of each request (a dict of headers) against an ASGI app whose lifespan is run around them."""
    out = []

    async def go():
        to_app, from_test = anyio.create_memory_object_stream(4)
        started, stopped = anyio.Event(), anyio.Event()

        async def lsend(m):
            (started if m["type"].startswith("lifespan.startup") else stopped).set()

        async def one(headers):
            got, asked = anyio.Event(), []

            async def receive():
                if asked:
                    await anyio.sleep_forever()                       # the client stays connected and sends nothing more
                asked.append(1)
                return dict(type="http.request", body=body, more_body=False)

            async def send(m):
                if m["type"] == "http.response.start":
                    out.append(m["status"])
                    got.set()
            scope = dict(type="http", asgi=dict(version="3.0"), http_version="1.1", method="POST", scheme="http", path="/mcp",
                         raw_path=b"/mcp", query_string=b"", root_path="", server=("127.0.0.1", 8790), client=("127.0.0.1", 5),
                         headers=[(k.lower().encode(), v.encode()) for k, v in headers.items()])
            async with anyio.create_task_group() as tg:
                tg.start_soon(app, scope, receive, send)
                with anyio.fail_after(10):
                    await got.wait()
                tg.cancel_scope.cancel()                              # the status is all we need (a good answer may stream)
        async with anyio.create_task_group() as tg:
            tg.start_soon(app, dict(type="lifespan", asgi=dict(version="3.0"), state={}), from_test.receive, lsend)
            await to_app.send(dict(type="lifespan.startup"))
            await started.wait()
            for h in requests:
                await one(h)
            await to_app.send(dict(type="lifespan.shutdown"))
            with anyio.move_on_after(5):
                await stopped.wait()
            tg.cancel_scope.cancel()
    anyio.run(go)
    return out


def test_http_app_keeps_the_host_check_behind_the_gate(mocks):
    server = ms.build_server(make_hub(mocks))
    plan = dict(host="192.168.1.20", port=8790, token="tok-tok-tok-tok-tok", generated=False,       # a network address: the SDK
                hosts=["127.0.0.1:*", "localhost:*", "[::1]:*", "192.168.1.20:*"],                    # alone would check nothing
                origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"])
    init = json.dumps(dict(jsonrpc="2.0", id=1, method="initialize",
                           params=dict(protocolVersion="2025-03-26", capabilities={}, clientInfo=dict(name="t", version="0")))).encode()
    ok = {"Authorization": "Bearer tok-tok-tok-tok-tok", "Accept": "application/json, text/event-stream",
          "Content-Type": "application/json", "Content-Length": str(len(init))}
    got = statuses(ms.http_app(server, plan), [
        {"Host": "127.0.0.1:8790"},                                        # no token
        dict(ok, Host="127.0.0.1:8790", Authorization="Bearer nope"),
        dict(ok, Host="127.0.0.1:8790"),
        dict(ok, Host="192.168.1.20:8790"),
        dict(ok, Host="evil.example:8790"),
        dict(ok, Host="127.0.0.1:8790", Origin="http://evil.example")], body=init)
    assert got[:4] == [401, 401, 200, 200], got
    assert got[4] in (400, 403, 421) and got[5] in (400, 403), got


def test_state_detail_gives_an_agent_no_lyrics_unless_sharing_is_on(mocks):
    hub = make_hub(mocks)
    real = hub.live

    def live_with(share):
        def live(s):
            d = dict(real(s))
            d["lyrics"] = dict(on=True, status="listening", detail="", lines=["meet me by the lighthouse at nine"])
            d["settings"] = dict(d.get("settings") or {}, senses=dict(voice=True, lyrics=True, room=True, pose=False, share_lyrics=share))
            return d
        return live
    hub.live = live_with(False)
    out = text_of(call(hub, "stage_state", {"detail": True}))
    assert "SHOW" in out and "lighthouse" not in out
    assert "lighthouse" not in text_of(call(hub, "stage_state", {"format": "json"}))
    hub.live = live_with(True)
    assert "lighthouse" in text_of(call(hub, "stage_state", {"detail": True}))


def test_agent_docs_say_what_the_limits_do_not_cover():
    agents = (public_docs() / "AGENTS.md").read_text(encoding="utf-8")
    guides = [agents] + [(ROOT / "integrations" / n / "README.md").read_text(encoding="utf-8") for n in ("hermes", "agy")]
    for text in guides:
        flat = " ".join(text.split())
        assert "bind only the tools that go through the MCP server" in flat or "bind the tools that go through the MCP server" in flat
        assert "shell" in flat and "reach the panel directly" in flat and "another machine" in flat and "scoped agent token" in flat
    flat = " ".join(agents.split())
    for word in ("!camera", "--allow-camera", "--token=TOKEN", "Authorization: Bearer", "--allow-remote", "share_lyrics",
                 "allow_safety", "per_minute", "delays when the command is sent"):
        assert word in flat, word
    assert '"unit": "bar", "stagger_beats"' not in flat                      # the old example promised a chase it cannot give
    assert "agy mcp add entheoloom -- python" in flat


def _empty_cell(hub, deck=0):
    """A (layer, column) of the mock's show that holds no clip."""
    s = hub.stages["main"]
    comp = hub.structure(s, hub.live(s))["comp"]
    slots = comp["decks"][deck].get("slots") or {}
    return next((l, c) for c in range(40) for l in range(len(comp["layers"])) if f"{l}:{c}" not in slots)


def test_preview_only_may_fill_an_empty_cell(mocks):
    """Putting a clip into an empty cell changes nothing on the output (an empty cell cannot be playing), so a
    preview-only agent may do it, and may cue it; the human's GO is still what shows it."""
    url, mock = mocks[0]
    hub = make_hub(mocks)
    clip_id = mock.pilot_state()["cells"][0][2]
    layer, column = _empty_cell(hub)
    res = call(hub, "stage_command", {"commands": [dict(cmd="slot_from_library", deck=0, layer=layer, column=column, clip_id=clip_id)]})
    assert not err(res), text_of(res)
    assert cmds(mock, "slot_from_library")
    layer, column = _empty_cell(hub)
    res = call(hub, "stage_command", {"commands": [dict(cmd="slot_from_generator", deck=0, layer=layer, column=column, generator="solid")]})
    assert not err(res), text_of(res)
    layer, column = _empty_cell(hub)
    res = call(hub, "stage_cue", {"column": column, "layer": layer, "clip_id": clip_id})          # fill and cue in one move
    assert not err(res), text_of(res)
    assert cmds(mock, "cue_cell")


def test_library_search_lists_the_3d_models_too(mocks):
    out = text_of(call(make_hub(mocks), "stage_library_search", {}))
    assert "3D MODELS" in out and "lattice" in out and "temple" in out


def test_a_preview_only_agent_may_put_a_3d_model_in_an_empty_cell_and_cue_it(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks)
    layer, column = _empty_cell(hub)
    res = call(hub, "stage_command", {"commands": [dict(cmd="slot_from_model", deck=0, layer=layer, column=column, model="temple")]})
    assert not err(res), text_of(res)
    assert cmds(mock, "slot_from_model")
    layer, column = _empty_cell(hub)
    res = call(hub, "stage_cue", {"column": column, "layer": layer, "clip_id": "model:lattice"})     # fill and cue in one move
    assert not err(res), text_of(res)
    assert [c for c in cmds(mock, "slot_from_model") if c.get("model") == "model:lattice"]
    assert cmds(mock, "cue_cell")


def test_preview_only_still_cannot_touch_a_filled_or_just_filled_cell(mocks):
    """Only the filling is allowed: the cell it filled is then a clip that is not playing, like any other."""
    url, mock = mocks[0]
    hub = make_hub(mocks)
    clip_id = mock.pilot_state()["cells"][0][2]
    layer, column = _empty_cell(hub)
    cell = dict(deck=0, layer=layer, column=column)
    for c in (dict(cmd="slot_clear", **cell), dict(cmd="slot_opts", name="x", **cell),
              dict(cmd="set", path=f"clip/0/{layer}/{column}/x", value=0.3)):
        assert "PREVIEW-only" in tool_err(hub, "stage_command", {"commands": [c]}), c
    assert not err(call(hub, "stage_command", {"commands": [dict(cmd="slot_from_library", clip_id=clip_id, **cell)]}))
    n = len(cmds(mock, "slot_from_library"))
    out = tool_err(hub, "stage_command", {"commands": [dict(cmd="slot_from_library", clip_id=clip_id, **cell)]})
    assert "PREVIEW-only" in out and "not playing" in out, out                                    # replacing is an edit of the show
    assert len(cmds(mock, "slot_from_library")) == n


def test_preview_only_cannot_randomize_or_preset_a_generator_that_is_not_playing(mocks):
    """Both rewrite a cell's generator controls, so they are cell edits like slot_opts."""
    url, mock = mocks[0]
    hub = make_hub(mocks)
    cell = dict(deck=0, layer=0, column=1)
    for c in (dict(cmd="slot_randomize_gen", **cell), dict(cmd="slot_gen_preset", preset="x", **cell)):
        out = tool_err(hub, "stage_command", {"commands": [c]})
        assert "PREVIEW-only" in out and "not playing" in out, (c, out)
        assert not cmds(mock, c["cmd"]), c


# ------------------------------------------------------------------------------------------------ a calibrated real object
def test_objcal_needs_the_mapping_grant_and_surf_is_never_allowed(mocks):
    url, mock = mocks[0]
    begin = {"cmd": "objcal", "op": "begin", "model": "model:lattice"}
    for hub in (make_hub(mocks), make_hub(mocks, live=("main",), safety=("main",))):
        out = tool_err(hub, "stage_command", {"commands": [begin], "target": "live"})
        assert "mapping" in out and "operator" in out, out
    assert not cmds(mock, "objcal") and mock.mapping.objcal.session is None
    hub = make_hub(mocks)                                            # the mapping grant alone: no live grant is needed
    hub.stages["main"].allow_mapping = True
    res = call(hub, "stage_command", {"commands": [begin, {"cmd": "objcal", "op": "point_add", "p": [0.1, 0.2, 0.3], "junk": 1}]})
    assert not err(res), text_of(res)
    assert wait_for(lambda: mock.mapping.objcal.session is not None and len(mock.mapping.objcal.session.points) == 1)
    sent = cmds(mock, "objcal")
    assert sent[0] == begin and "junk" not in sent[1] and "adjust" not in sent[1]
    assert "op" in tool_err(hub, "stage_command", {"commands": [{"cmd": "objcal", "op": "banana"}]})
    assert "model" in tool_err(hub, "stage_command", {"commands": [{"cmd": "objcal", "op": "begin", "model": "../x"}]})
    assert not err(call(hub, "stage_command", {"commands": [{"cmd": "objcal", "op": "cancel"}]}))
    assert wait_for(lambda: mock.mapping.objcal.session is None)
    hub = make_hub(mocks, live=("main",), safety=("main",))          # every grant there is: mapping surfaces stay the human's
    hub.stages["main"].allow_mapping = hub.stages["main"].allow_camera = True
    out = tool_err(hub, "stage_command", {"commands": [{"cmd": "surf", "op": "add"}], "target": "live"})
    assert "surf" in out and not cmds(mock, "surf")
    assert "mapping" in text_of(call(hub, "stage_list"))
    assert "mapping" not in text_of(call(make_hub(mocks), "stage_list")).split("fleet")[0]


def test_objcal_is_rate_limited_as_any_command(mocks):
    hub = make_hub(mocks, per_minute=3)
    hub.stages["main"].allow_mapping = True
    sel = {"cmd": "objcal", "op": "lens_clear"}
    out = tool_err(hub, "stage_command", {"commands": [sel] * 4})
    assert "rate limit" in out


def test_the_mapping_flag_in_specs_config_and_options(tmp_path):
    s = ms.parse_stage_spec("main=http://127.0.0.1:9999#abc!mapping")
    assert s.allow_mapping and not s.allow_live and s.public()["allow_mapping"] is True and "object calibration" in s.rights()
    assert not ms.parse_stage_spec("main=http://127.0.0.1:9999#abc!live!camera").allow_mapping
    with pytest.raises(ValueError, match="!mapping"):
        ms.parse_stage_spec("main=http://127.0.0.1:9999#abc!banana")
    cfg = tmp_path / "stages.json"
    cfg.write_text(json.dumps(dict(stages=[dict(name="a", url="http://127.0.0.1:1", token="t", allow_mapping=True),
                                           dict(name="b", url="http://127.0.0.1:2", token="t")])), encoding="utf-8")
    hub, _ = ms.make_hub(["--config", str(cfg)], environ={})
    assert hub.stages["a"].allow_mapping and not hub.stages["b"].allow_mapping
    hub, _ = ms.make_hub(["--config", str(cfg), "--allow-mapping", "b"], environ={})
    assert hub.stages["b"].allow_mapping
    assert "mapping" in ms.GRANTS


def test_the_projector_control_follows_the_next_rule_and_the_state_lists_calibrated_objects(mocks):
    url, mock = mocks[0]
    live = make_hub(mocks, live=("main",))
    cell = dict(deck=0, layer=0, column=1)
    assert not err(call(live, "stage_command", {"commands": [dict(cmd="slot_from_model", model="lattice", **cell)], "target": "live"}))
    hub = make_hub(mocks)
    out = tool_err(hub, "stage_set", {"path": "clip/0/0/1/gen/projector", "value": 1})
    assert "not playing" in out and not [c for c in cmds(mock, "set") if "projector" in c["path"]]
    assert not err(call(live, "stage_cue", {"column": 1, "layer": 0}))
    assert not err(call(live, "stage_go", {"unit": "now"}))
    assert wait_for(lambda: mock.live["transport"]["playing"].get("0", {}).get("cell") == [0, 1])
    res = call(hub, "stage_set", {"path": "clip/0/0/1/gen/projector", "value": 1})
    assert not err(res), text_of(res)
    sent = [c for c in cmds(mock, "set") if "projector" in c["path"]][-1]
    assert sent["adjust"] == "next"
    assert "OBJECTS" not in text_of(call(hub, "stage_state", {"detail": True}))
    st = mock.mapping                                           # the operator calibrates the lattice
    st.object_command(dict(cmd="objcal", op="begin", model="model:lattice"))
    for i, q in enumerate([[x, y, z] for x in (-0.5, 0.5) for y in (-0.4, 0.4) for z in (-0.3, 0.3)][:7]):
        st.object_command(dict(cmd="objcal", op="point_add", p=q, x=640 + 900 * q[0] / (q[2] + 3), y=400 + 900 * q[1] / (q[2] + 3)))
    assert wait_for(lambda: (mock.mapping.objcal.session is not None and mock.mapping.objcal.session.fit is not None), 5.0)
    st.object_command(dict(cmd="objcal", op="accept"))
    assert wait_for(lambda: "OBJECTS" in text_of(call(hub, "stage_state", {"detail": True})), 5.0)
    line = next(L for L in text_of(call(hub, "stage_state", {"detail": True})).splitlines() if L.startswith("OBJECTS"))
    assert "model:lattice" in line and "px" in line


def test_a_config_grants_only_on_a_real_true(tmp_path):
    cfg = tmp_path / "stages.json"
    grants = ("allow_live", "allow_safety", "allow_camera", "allow_mapping")
    for junk in ("false", "true", "no", 1, 0, "0", [], {}, None, [True]):
        cfg.write_text(json.dumps(dict(stages=[dict(name="a", url="http://127.0.0.1:1", token="t", **{g: junk for g in grants})])), encoding="utf-8")
        hub, _ = ms.make_hub(["--config", str(cfg)], environ={})
        s = hub.stages["a"]
        assert not any(getattr(s, g) for g in grants), junk
        assert s.rights() == "preview only", junk
    cfg.write_text(json.dumps(dict(stages=[dict(name="a", url="http://127.0.0.1:1", token="t", **{g: True for g in grants})])), encoding="utf-8")
    s = ms.make_hub(["--config", str(cfg)], environ={})[0].stages["a"]
    assert all(getattr(s, g) for g in grants)


# ------------------------------------------------------------------------------------------------ hands-on flying (stage.humanfly)
def test_state_says_whether_a_human_is_flying_by_hand(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks)
    d = json.loads(text_of(call(hub, "stage_state", {"format": "json"})))
    assert d["fly_by_hand"] == dict(on=False, mode="camera", human_has_controls=False, target=None, idle_s=8.0)
    mock.submit(dict(cmd="humanfly", on=True, mode="model"))
    assert wait_for(lambda: mock.live["humanfly"]["on"] is True)
    text = text_of(call(hub, "stage_state"))
    assert "fly by hand: on (model)" in text
    assert json.loads(text_of(call(hub, "stage_state", {"format": "json"})))["fly_by_hand"]["mode"] == "model"


def test_fly_tool_hands_back_always_and_flies_only_on_a_live_stage(mocks):
    url, mock = mocks[0]
    hub = make_hub(mocks)
    res = call(hub, "stage_fly", {"action": "state"})
    assert not err(res) and "fly by hand: off" in text_of(res)
    for args in ({"action": "on"}, {"action": "move", "z": 1.0, "seconds": 2.0}, {"action": "mode", "mode": "model"}, {"action": "reset"}):
        res = call(hub, "stage_fly", args)
        assert err(res) and "PREVIEW-only" in text_of(res), args
    assert not cmds(mock, "humanfly")
    for action in ("off", "stop"):                                       # handing the keys back, or stopping: always allowed
        assert not err(call(hub, "stage_fly", {"action": action})), action
    assert cmds(mock, "humanfly") == [dict(cmd="humanfly", on=False), dict(cmd="humanfly", stop=True)]
    hub = make_hub(mocks, live=("main",))
    res = call(hub, "stage_fly", {"action": "move", "z": 1.0, "look_x": -0.5, "seconds": 3.0, "fast": True})
    assert not err(res), text_of(res)
    assert cmds(mock, "humanfly")[-1] == dict(cmd="humanfly", on=True, axes=dict(x=0.0, y=0.0, z=1.0, lx=-0.5, ly=0.0), for_s=3.0, fast=True, slow=False)
    assert not err(call(hub, "stage_fly", {"action": "mode", "mode": "model"}))
    assert wait_for(lambda: mock.live["humanfly"]["mode"] == "model" and mock.live["humanfly"]["on"])
    assert err(call(hub, "stage_fly", {"action": "move", "z": 3.0}))     # out of range: the tool says so
    assert err(call(hub, "stage_fly", {"action": "mode"}))
    assert not err(call(hub, "stage_fly", {"action": "idle", "idle_s": 20}))
    assert wait_for(lambda: mock.live["humanfly"]["idle_s"] == 20)


def test_humanfly_through_the_command_tool_follows_the_same_rule(mocks):
    hub = make_hub(mocks)
    main = hub.stages["main"]
    assert hub.prepare(main, dict(cmd="humanfly", on=False, mode="model")) == dict(cmd="humanfly", on=False)
    assert hub.prepare(main, dict(cmd="humanfly", stop=True)) == dict(cmd="humanfly", stop=True)
    with pytest.raises(ms.StageError):
        hub.prepare(main, dict(cmd="humanfly", on=True))
    live = make_hub(mocks, live=("main",))
    c = live.prepare(live.stages["main"], dict(cmd="humanfly", on=True, axes=dict(x=1.0), for_s=2.0))
    assert c == dict(cmd="humanfly", on=True, axes=dict(x=1.0), for_s=2.0) and "adjust" not in c


# ------------------------------------------------------------------ morph anchors (stage_anchors)
def test_anchors_tool_reads_anywhere_and_writes_only_with_the_live_grant_and_never_over_a_hand_s_work(mocks):
    url, mock = mocks[0]
    face = dict(eye_l=[-0.25, 0.3, 0.6], eye_r=[0.25, 0.3, 0.6], mouth=[0.0, -0.2, 0.65])
    hub = make_hub(mocks)                                               # PREVIEW-only: reading is fine, writing is not
    res = call(hub, "stage_anchors", {"action": "state"})
    assert not err(res) and "- lattice: no anchors" in text_of(res) and "vision agent: none" in text_of(res)
    assert "off for you" in text_of(res) and "--anchor-agent on" in text_of(res)      # the agent is opt-in: an AI's place uses the shape
    for args in ({"action": "set", "model": "lattice", "points": face}, {"action": "clear", "model": "lattice"},
                 {"action": "place", "model": "lattice"}, {"action": "find", "model": "lattice"}):
        res = call(hub, "stage_anchors", args)
        assert err(res) and "PREVIEW-only" in text_of(res), args        # anchors change how the model morphs on LIVE
    assert cmds(mock, "anchors") == []
    hub = make_hub(mocks, live=("main",))
    assert not err(call(hub, "stage_anchors", {"action": "place", "model": "temple"}))
    assert "temple: anchors by geometry, confidence 0.4" in text_of(call(hub, "stage_anchors", {"action": "state"}))
    assert not err(call(hub, "stage_anchors", {"action": "clear", "model": "temple"}))
    assert "temple: no anchors" in text_of(call(hub, "stage_anchors", {"action": "state", "model": "temple"}))
    res = call(hub, "stage_anchors", {"action": "set", "model": "lattice", "points": face})
    assert not err(res), text_of(res)
    assert cmds(mock, "anchors")[-1] == dict(cmd="anchors", model="lattice", op="set", points=face)
    one = text_of(call(hub, "stage_anchors", {"action": "state", "model": "lattice"}))
    assert "eye_l [-0.25, 0.3, 0.6]" in one and "placed by hand" in one   # (the mock calls every set a hand's: as if the operator had)
    # what a person placed by hand is not an agent's to change: nothing is sent
    n = len(cmds(mock, "anchors"))
    for args in ({"action": "set", "model": "lattice", "points": dict(face, mouth=[0.0, -0.3, 0.6])},
                 {"action": "clear", "model": "lattice"}, {"action": "place", "model": "lattice"},
                 {"action": "find", "model": "lattice"}):
        res = call(hub, "stage_anchors", args)
        assert err(res) and "placed by hand" in text_of(res) and "operator" in text_of(res), args
    assert len(cmds(mock, "anchors")) == n
    assert "lattice: anchors by hand" in text_of(call(hub, "stage_anchors", {"action": "state"}))
    for bad in ({"action": "set", "model": "temple", "points": dict(a=[0, 0, 0], b=[0.3, 0, 0], c=[0.6, 0, 0])},
                {"action": "set", "model": "temple"}, {"action": "place"}, {"action": "find", "model": "nope"},
                {"action": "more"}):
        assert err(call(hub, "stage_anchors", bad)), bad
    assert "more" not in ms.ANCHOR_ACTIONS                              # allowing more agent placings is the operator's
    assert err(call(hub, "stage_command", {"commands": [dict(cmd="anchors", model="lattice", op="clear")]}))    # only by its own tool
    assert err(call(hub, "stage_command", {"commands": [dict(cmd="anchors", op="more", confirm=True)]}))


# ------------------------------------------------------------------------------------------------ figures that play with the room
def test_figures_are_read_said_changed_and_only_suggested(mocks):
    hub, mock = make_hub(mocks), mocks[0][1]
    wait_for(lambda: mock.figures.watch() or mock.figures.api().get("room"), 30)
    t = text_of(call(hub, "stage_figures", dict(action="state", stage="main")))
    assert "things in the made-up test room: " in t and "leaf: Leaf 1" in t and "as data: {" in t and "to the person as a suggestion" in t
    was = mock.figures.scene
    r = call(hub, "stage_figures", dict(action="say", stage="main", text="make a fairy hide behind the big plant whenever the bass drops", why="the plant is free"))
    assert not err(r) and "suggested" in text_of(r) and "When the bass drops the fairy hides behind the biggest plant" in text_of(r)
    assert mock.figures.scene is was and mock.figures.ideas[-1]["why"] == "the plant is free"
    r = call(hub, "stage_figures", dict(action="say", stage="main", text="a dragon hides behind a leaf"))
    assert err(r) and "dragon" in text_of(r)
    mock.figures.allow, mock.figures.touched = True, -1e9                       # the person lets agents work in the scene
    r = call(hub, "stage_figures", dict(action="change", stage="main", rule=1, text="every 2 bars the fairy waves"))
    assert not err(r) and "1. Every 2 bars the fairy waves" in text_of(r) and mock.figures.scene is not was
    many = len(mock.figures.scene["rules"])
    assert not err(call(hub, "stage_figures", dict(action="drop", stage="main", rule=many))) and len(mock.figures.scene["rules"]) == many - 1
    for bad in (dict(action="say"), dict(action="change", text="a fairy waves"), dict(action="set", scene=dict(figures=3)), dict(action="drop", rule=99)):
        assert err(call(hub, "stage_figures", dict(bad, stage="main")))


def test_hands_play_needs_a_live_stage_and_says_what_it_can_touch(mocks):
    hub = make_hub(mocks, live=("main",))
    assert "do not play" in text_of(call(hub, "stage_hands_play"))
    n = len(mocks[0][1].log)
    assert not err(call(hub, "stage_hands_play", {"on": True, "things": []}))
    sent = [c for c in mocks[0][1].log[n:] if c.get("cmd") == "hands_play"]
    assert sent and sent[-1]["on"] is True and sent[-1]["things"] == []
    assert err(call(hub, "stage_hands_play", {"do": "punch"}))
    assert err(call(make_hub(mocks), "stage_hands_play", {"on": True})), "a stage that is not live-allowed"
