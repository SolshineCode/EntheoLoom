"""`entheoloom ctl`: every control of a running Stage from a terminal (for example over SSH on the Stage machine),
through the same tools and rules as `entheoloom mcp`. The Stage here is a fake: nothing listens and nothing is sent
over a network."""
import json
import socket

import pytest

from entheoloom import cli
from entheoloom import ctl
from stage import mcp_server as ms

LIVE = {"revision": 1, "clock": {"bpm": 120.0, "beat": 5.0}, "audio": {}, "transport": {"playing": {}, "cued": {}},
        "values": {"comp/master": 1.0}, "showpilot": {}, "safety": {}, "fps": 60}
STRUCT = {"revision": 1, "comp": {"deck": 0, "decks": [{"columns": 8}], "layers": [{"name": "A", "effects": []}]}}


class FakeStage:
    """Answers the panel API the way a running Stage does, and remembers what it was sent."""

    def __init__(self):
        self.calls, self.tokens = [], []

    def __call__(self, hub, s, path, body=None, raw=False):
        self.calls.append((path, body))
        self.tokens.append(s.token)
        if raw:
            raise ms.StageError("404 no picture")
        if path.startswith("/api/live"):
            return dict(LIVE)
        if path.startswith("/api/structure"):
            return dict(STRUCT)
        if path == "/api/cmd":
            return {"ids": list(range(len(body)))}
        return {}

    def sent(self):
        return [b for p, b in self.calls if p == "/api/cmd"]


@pytest.fixture
def stage(tmp_path, monkeypatch):
    """A Stage 'running' with its note, the panel's key in it."""
    fake = FakeStage()
    monkeypatch.setattr(ctl.CtlHub, "_http", lambda self, s, path, body=None, raw=False: fake(self, s, path, body, raw))
    monkeypatch.setattr(ctl.CtlHub, "_settle", lambda self, *a, **k: ("what changed: (test)", False))
    fake.note = dict(pid=1, port=8771, host="127.0.0.1", started=0, url="http://127.0.0.1:8771/?k=tok-from-note")
    monkeypatch.setattr(cli, "_running", lambda state: (dict(fake.note), True))
    monkeypatch.delenv("ENTHEOLOOM_TOKEN", raising=False)
    fake.state = tmp_path
    return fake


def run(stage, *argv):
    return cli.main(["ctl", *argv, "--state", str(stage.state)])


def test_every_registry_action_is_listed_with_help(capsys):
    acts = ctl.actions()
    assert {a.tool for a in acts.values()} == set(ms.TOOLS)
    assert cli.main(["ctl", "list"]) == 0
    out = capsys.readouterr().out
    for name, a in acts.items():
        assert name in out and a.summary, name
        assert cli.main(["ctl", "help", name]) == 0
        h = capsys.readouterr().out
        for p in a.params:
            assert "--" + p.name.replace("_", "-") in h, (name, p.name)


def test_list_json(capsys):
    assert cli.main(["ctl", "list", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert {a["action"] for a in d["actions"]} == set(ctl.actions()) | {"watch"}


def test_state_prints_the_scene_as_json(stage, capsys):
    assert run(stage, "state") == 0
    d = json.loads(capsys.readouterr().out)
    assert d["bpm"] == 120.0 and d["agent_may"].startswith("preview only")


def test_the_key_comes_from_the_note_then_env_then_flag(stage, monkeypatch, capsys):
    assert run(stage, "state") == 0
    assert stage.tokens[-1] == "tok-from-note"
    monkeypatch.setenv("ENTHEOLOOM_TOKEN", "tok-from-env")
    assert run(stage, "state") == 0
    assert stage.tokens[-1] == "tok-from-env"
    assert run(stage, "state", "--token", "-tok-flag") == 0
    assert stage.tokens[-1] == "-tok-flag"


def test_no_key_anywhere_is_a_bad_argument(stage, capsys):
    del stage.note["url"]
    assert run(stage, "state") == ctl.BAD_ARGS
    assert "--token" in capsys.readouterr().err


def test_not_running_is_exit_3(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_running", lambda state: (None, False))
    assert cli.main(["ctl", "state", "--state", str(tmp_path)]) == ctl.NOT_RUNNING
    assert "entheoloom play" in capsys.readouterr().err


def test_arguments_are_checked_before_anything_is_sent(stage, capsys):
    assert run(stage, "cue") == ctl.BAD_ARGS                          # --column is required
    assert run(stage, "cue", "--column", "two") == ctl.BAD_ARGS
    assert run(stage, "go", "--unit", "sometime") == ctl.BAD_ARGS
    assert run(stage, "command", "--commands", "not json") == ctl.BAD_ARGS
    assert run(stage, "nonsense") == ctl.BAD_ARGS
    assert stage.sent() == []


def test_a_cue_goes_to_the_preview_without_any_grant(stage, capsys):
    assert run(stage, "cue", "--column", "2") == 0
    assert stage.sent() and stage.sent()[0][0]["cmd"].startswith("cue")


def test_go_and_live_edits_are_refused_without_allow_live(stage, capsys):
    assert run(stage, "go") == ctl.REFUSED
    assert "--allow-live" in capsys.readouterr().err
    assert run(stage, "set", "--path", "layer/0/opacity", "--value", "0.5", "--target", "live") == ctl.REFUSED
    assert stage.sent() == []
    assert run(stage, "go", "--allow-live") == 0
    assert stage.sent()[-1][0]["cmd"] == "go"


def test_blackout_needs_allow_safety(stage, capsys):
    assert run(stage, "safety", "--action", "blackout_on") == ctl.REFUSED
    assert "--allow-safety" in capsys.readouterr().err
    assert stage.sent() == []
    assert run(stage, "safety", "--action", "blackout_on", "--allow-safety") == 0
    assert stage.sent()[-1][0]["cmd"] == "blackout"


def test_json_output_wraps_the_answer(stage, capsys):
    capsys.readouterr()
    assert run(stage, "cue", "--column", "1", "--json") == 0
    d = json.loads(capsys.readouterr().out)
    assert d["ok"] is True and d["action"] == "cue"
    assert run(stage, "go", "--json") == ctl.REFUSED
    d = json.loads(capsys.readouterr().out)
    assert d["ok"] is False and d["exit"] == ctl.REFUSED and d["error"]


def test_only_this_computer_is_reached(stage, capsys):
    assert run(stage, "state", "--stage", "http://192.168.1.20:8770") == ctl.BAD_ARGS
    assert "SSH" in capsys.readouterr().err
    assert run(stage, "state", "--stage", "http://127.0.0.1:8771") == 0


def test_no_listener_is_ever_opened(stage, monkeypatch, capsys):
    def no(*a, **k):
        raise AssertionError("ctl must not listen")
    monkeypatch.setattr(socket.socket, "bind", no)
    monkeypatch.setattr(socket.socket, "listen", no)
    for argv in (("state",), ("cue", "--column", "0"), ("list",), ("help", "go")):
        assert run(stage, *argv) == 0, argv


def test_the_agent_header_marks_ctl_as_an_agent():
    hub = ctl.CtlHub([ms.Stage("local", "http://127.0.0.1:8770", "t")])
    assert hub._info(hub.stage())["client"]["name"] == "entheoloom ctl"


def test_watch_prints_a_line_per_poll(stage, capsys):
    capsys.readouterr()
    assert run(stage, "watch", "--count", "2", "--every", "0") == 0
    lines = [x for x in capsys.readouterr().out.splitlines() if x.strip()]
    assert len(lines) == 2 and "bpm" in lines[0]


def test_the_noted_key_never_goes_to_another_port(stage, capsys):
    assert run(stage, "state", "--stage", "http://127.0.0.1:9999") == ctl.BAD_ARGS
    assert stage.calls == []
    assert run(stage, "state", "--stage", "http://127.0.0.1:9999", "--token", "its-own") == 0
    assert stage.tokens[-1] == "its-own"


@pytest.mark.parametrize("url", ["http://127.0.0.1:8771/?k=PASTED", "http://127.0.0.1.example.org:8771", "http://127.0.0.1@example.org:8771",
                                 "https://127.0.0.1:8771", "http://127.0.0.1", "http://127.0.0.1:99999999", "http://[", "nonsense"])
def test_a_wrong_address_is_refused_and_not_repeated(stage, capsys, url):
    assert run(stage, "state", "--stage", url, "--token", "x") == ctl.BAD_ARGS
    out = capsys.readouterr()
    assert "PASTED" not in out.out + out.err and stage.calls == []


def test_a_panel_on_one_network_address_only_is_not_reached(stage, capsys):
    stage.note["host"] = "192.168.1.5"
    assert run(stage, "state") == ctl.BAD_ARGS and "--host" in capsys.readouterr().err
    assert stage.calls == []


@pytest.mark.parametrize("host, url", [("0.0.0.0", "http://127.0.0.1:8771"), ("::", "http://127.0.0.1:8771"), ("::1", "http://[::1]:8771"),
                                       ("localhost", "http://127.0.0.1:8771")])
def test_a_panel_open_to_the_network_is_reached_on_this_computer(host, url):
    assert ctl._noted_url(dict(host=host, port=8771)) == url


def test_the_key_is_never_printed(stage, monkeypatch, capsys):
    lines = [("state",), ("state", "--json"), ("cue", "--column", "1"), ("go",), ("go", "--json"), ("list",), ("help", "go"), ("nonsense",),
             ("watch", "--count", "1", "--every", "0"), ("look",), ("list-stages",), ("stages",), ("cue",)]
    for argv in lines:
        run(stage, *argv)

    def gone(self, s, path, body=None, raw=False):
        raise ms.StageError(f"stage {s.name} is unreachable at {s.url} (refused); is Stage running?")
    monkeypatch.setattr(ctl.CtlHub, "_http", gone)
    assert run(stage, "state") == ctl.NOT_RUNNING
    out = capsys.readouterr()
    assert "tok-from-note" not in out.out + out.err


def test_the_other_grants_are_separate(stage, capsys):
    """--allow-live is not a key to everything, and each flag opens only its own part, as on the MCP server."""
    assert run(stage, "safety", "--action", "blackout_on", "--allow-live") == ctl.REFUSED
    assert run(stage, "go", "--allow-safety", "--allow-camera", "--allow-mapping") == ctl.REFUSED
    camera = '[{"cmd": "slot_from_source", "layer": 0, "column": 0, "source": "camera:0"}]'
    assert run(stage, "command", "--commands", camera, "--allow-live") == ctl.REFUSED
    assert stage.sent() == []


def test_the_limits_of_a_number_are_the_mcp_tools_own(stage, capsys):
    for argv in (("cue", "--column", "-1"), ("library-search", "--limit", "0"), ("library-search", "--limit", "101"),
                 ("set", "--path", "layer/0/opacity", "--value", "nan"), ("theme", "--action", "reorder", "--order", '["a"]')):
        assert run(stage, *argv) == ctl.BAD_ARGS, argv
    assert stage.calls == []


def test_ctl_works_without_the_mcp_sdk_and_leaves_pydantic_as_it_was(monkeypatch):
    import sys
    real = sys.modules.get("pydantic")
    ctl._tools(ctl.CtlHub([]))
    assert sys.modules.get("pydantic") is real
    monkeypatch.setitem(sys.modules, "pydantic", None)
    monkeypatch.setitem(sys.modules, "mcp", None)
    assert set(ctl._tools(ctl.CtlHub([]))) == set(ms.TOOLS)


def test_no_argument_of_an_action_is_taken_for_one_of_ctls_own():
    own = {x.lstrip("-") for x in ctl.GLOBAL_VALUE + ctl.GLOBAL_FLAGS}
    for a in ctl.actions().values():
        assert not own & {p.name.replace("_", "-") for p in a.params}, a.name


def test_a_proxy_is_never_handed_the_key(monkeypatch):
    """A real panel address and a proxy in the environment: the request goes to the panel."""
    import http.server
    import threading
    got = {"panel": [], "proxy": []}

    def serve(name):
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                got[name].append(self.headers.get("X-Token"))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *a):
                pass
        s = http.server.HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        return s
    panel, proxy = serve("panel"), serve("proxy")
    try:
        monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{proxy.server_port}")
        monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{proxy.server_port}")
        monkeypatch.delenv("NO_PROXY", raising=False)
        hub = ctl.CtlHub([ms.Stage("local", f"http://127.0.0.1:{panel.server_port}", "key")])
        assert hub._http(hub.stage(), "/api/live") == {}
        assert got == {"panel": ["key"], "proxy": []}
    finally:
        for s in (panel, proxy):
            s.shutdown()
            s.server_close()


@pytest.mark.parametrize("argv", [("--every",), ("--count", "0"), ("--every", "-1"), ("--every", "nan"), ("--evry", "2"), ("--count", "x")])
def test_watch_refuses_what_it_does_not_know(stage, argv):
    assert run(stage, "watch", *argv) == ctl.BAD_ARGS
    assert stage.calls == []


def test_ctl_is_in_the_help():
    assert cli.COMMANDS["ctl"].group == "Perform"


def test_with_a_real_engine_and_panel_server_the_whole_way(tmp_path, monkeypatch, capsys):
    """No stand-in: play's own note, the real panel server on this computer (no window), a renewed key, the session log."""
    import threading
    import time

    from stage import app, engine as se, library as sl, obs
    state = tmp_path / "state"
    (tmp_path / "lib").mkdir()
    (tmp_path / "panel").mkdir()
    lib = sl.Library(tmp_path / "lib")
    eng = se.Engine(tmp_path / "lib", state, library=lib)
    log = obs.SessionLog(state / "sessions", thread=False)
    eng.attach_obs(log)
    monkeypatch.setattr(cli, "is_ours", lambda pid: True)
    monkeypatch.delenv("ENTHEOLOOM_TOKEN", raising=False)
    unwrap, server, end = cli._note_bound_port(state, "127.0.0.1"), None, threading.Event()

    def frames():
        while not end.wait(0.02):
            eng.frame(1 / 60)
    t = threading.Thread(target=frames, daemon=True)
    try:
        server = app.start_server(eng, lib, tmp_path / "panel", "127.0.0.1", 0)
        t.start()

        def ctl_(*argv):
            code = cli.main(["ctl", *argv, "--state", str(state)])
            out = capsys.readouterr()
            assert not any(k in out.out + out.err for k in keys)
            return code, out.out + out.err
        keys = [server.token]
        code, out = ctl_("state")
        assert code == 0 and "bpm" in json.loads(out)
        opacity = eng.live()["values"]["layer/0/opacity"]
        assert ctl_("set", "--path", "layer/0/opacity", "--value", "0.25")[0] == 0
        assert ctl_("go")[0] == ctl.REFUSED
        assert ctl_("set", "--path", "layer/0/opacity", "--value", "0.25", "--target", "live")[0] == ctl.REFUSED
        assert eng.live()["values"]["layer/0/opacity"] == opacity             # the output did not move
        assert ctl_("set", "--path", "layer/0/opacity", "--value", "0.25", "--target", "live", "--allow-live")[0] == 0
        time.sleep(0.1)
        assert eng.live()["values"]["layer/0/opacity"] == pytest.approx(0.25)
        keys.append(server.rotate_token())
        assert ctl_("state")[0] == 0                                           # with the new key
        assert ctl_("state", "--token", keys[0])[0] == ctl.REFUSED
    finally:
        end.set()
        if t.is_alive():
            t.join(5)
        if server is not None:
            server.stop()
        unwrap()
        cli.clear_run(state)
        eng.close()
        lib.close()
    left = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert any("sessions" in p.parts for p in left)
    text = b"".join(p.read_bytes() for p in left)
    assert b"entheoloom ctl" in text and not any(k.encode() in text for k in keys)
