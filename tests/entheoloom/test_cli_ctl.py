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
    """A Stage 'running' with its run note and token file in a state folder."""
    fake = FakeStage()
    monkeypatch.setattr(ctl.CtlHub, "_http", lambda self, s, path, body=None, raw=False: fake(self, s, path, body, raw))
    monkeypatch.setattr(ctl.CtlHub, "_settle", lambda self, *a, **k: ("what changed: (test)", False))
    monkeypatch.setattr(cli, "_running", lambda state: ({"pid": 1, "port": 8771, "host": "127.0.0.1"}, True))
    (tmp_path / cli.RUN_FILE).write_text(json.dumps(dict(pid=1, port=8771, host="127.0.0.1", started=0)), encoding="utf-8")
    (tmp_path / cli.TOKEN_FILE).write_text("tok-from-file", encoding="utf-8")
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


def test_the_token_comes_from_the_state_folder_then_env_then_flag(stage, monkeypatch, capsys):
    assert run(stage, "state") == 0
    assert stage.tokens[-1] == "tok-from-file"
    monkeypatch.setenv("ENTHEOLOOM_TOKEN", "tok-from-env")
    assert run(stage, "state") == 0
    assert stage.tokens[-1] == "tok-from-env"
    assert run(stage, "state", "--token", "-tok-flag") == 0
    assert stage.tokens[-1] == "-tok-flag"


def test_no_token_anywhere_is_a_bad_argument(stage, capsys):
    (stage.state / cli.TOKEN_FILE).unlink()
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
    assert stage.sent()[-1][0] == {"cmd": "blackout", "op": "on"} or stage.sent()[-1][0]["cmd"] == "blackout"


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


def test_ctl_is_in_the_help():
    assert cli.COMMANDS["ctl"].group == "Perform"
