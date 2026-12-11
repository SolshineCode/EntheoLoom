"""The `entheoloom` command: one front door for playing, making loops, importing, checking and stopping."""
import json
import os
import sys
from pathlib import Path

import pytest

from entheoloom import cli

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def calls(monkeypatch):
    """Replace every wrapped program with a recorder, so dispatch is tested without opening windows."""
    seen = []

    def fake(target):
        def run(argv):
            seen.append((target, list(argv)))
            return 0
        return run
    monkeypatch.setattr(cli, "_run_target", lambda target, argv: fake(target)(argv))
    monkeypatch.setattr(cli, "_play", lambda argv: fake("play")(argv))
    return seen


def test_no_arguments_plays(calls):
    assert cli.main([]) == 0
    assert calls == [("play", [])]


def test_options_without_a_command_go_to_play(calls):
    assert cli.main(["--windowed", "--monitor", "1"]) == 0
    assert calls == [("play", ["--windowed", "--monitor", "1"])]


@pytest.mark.parametrize("word", ["play", "start", "stage"])
def test_play_and_its_other_names(calls, word):
    cli.main([word, "--no-midi"])
    assert calls == [("play", ["--no-midi"])]


@pytest.mark.parametrize("word,target", [("make", "studio.export"), ("import", "loopkit.ingest"), ("depth", "loopkit.depth"),
                                         ("cutout", "loopkit.cutout_video"), ("from-recording", "loopkit.from_recording")])
def test_library_commands_get_the_projects_library_unless_one_is_named(calls, word, target):
    cli.main([word, "thing"])
    assert calls[-1] == (target, ["thing", "--library", str(cli.default_library())])
    cli.main([word, "thing", "--library", "elsewhere"])
    assert calls[-1] == (target, ["thing", "--library", "elsewhere"])
    cli.main([word, "thing", "--library=elsewhere"])
    assert calls[-1] == (target, ["thing", "--library=elsewhere"])


def test_help_for_a_wrapped_command_is_not_given_a_library(calls):
    cli.main(["make", "--help"])
    assert calls[-1] == ("studio.export", ["--help"])


@pytest.mark.parametrize("word,target", [("bench", "studio.bench"), ("drums", "stage.tools.drumeval"),
                                         ("soundcheck", "stage.tools.soundcheck")])
def test_tools_pass_their_arguments_straight_through(calls, word, target):
    cli.main([word, "a", "--b"])
    assert calls[-1] == (target, ["a", "--b"])


def test_preview_picks_the_sheet_tool(calls):
    cli.main(["preview", "looks", "metatron"])
    assert calls[-1] == ("studio.sheet", ["metatron"])
    cli.main(["preview", "effects", "--clips", "a,b"])
    assert calls[-1] == ("stage.render.sheet", ["--clips", "a,b"])
    assert cli.main(["preview", "nonsense"]) == 2


def test_an_unknown_command_names_the_nearest_one(calls, capsys):
    assert cli.main(["imprt", "x.mp4"]) == 2
    err = capsys.readouterr().err
    assert "imprt" in err and "import" in err
    assert calls == []


def test_help_lists_every_command(capsys):
    assert cli.main(["help"]) == 0
    out = capsys.readouterr().out
    for name in cli.COMMANDS:
        assert name in out, name
    assert "entheoloom" in out
    assert cli.main(["--help"]) == 0 and cli.main(["-h"]) == 0


def test_help_for_one_command(capsys):
    assert cli.main(["help", "stop"]) == 0
    assert "stop" in capsys.readouterr().out
    assert cli.main(["help", "nonsense"]) == 2


def test_every_command_has_a_summary_and_a_handler():
    for name, c in cli.COMMANDS.items():
        assert c.summary and c.summary[0].isupper() and callable(c.run), name
        assert "—" not in c.summary and "—" not in (c.detail or ""), name


def test_version(capsys):
    assert cli.main(["version"]) == 0
    assert "EntheoLoom" in capsys.readouterr().out
    assert cli.main(["--version"]) == 0


def test_looks_lists_looks_and_palettes(capsys):
    assert cli.main(["looks"]) == 0
    out = capsys.readouterr().out
    assert "metatron" in out and "ring_tunnel" in out and "Palettes" in out and "gold" in out
    assert cli.main(["looks", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert "metatron" in [x["name"] for x in d["looks"]] and "gold" in d["palettes"]


def test_library_on_an_empty_folder(tmp_path, capsys):
    (tmp_path / "clips").mkdir()
    assert cli.main(["library", "--library", str(tmp_path)]) == 0
    assert "No loops" in capsys.readouterr().out
    assert cli.main(["library", "--library", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["clips"] == []


def test_library_on_a_missing_folder_says_how_to_make_loops(tmp_path, capsys):
    assert cli.main(["library", "--library", str(tmp_path / "nope")]) == 1
    assert "entheoloom make" in capsys.readouterr().out


def test_library_row_from_a_sidecar():
    data = dict(beats=8, bpm=120.0, width=1280, height=720, codec="hap_q", tags=["a", "b"], alpha="straight",
                control_maps={"depth": "x.depth.mov"}, video_bytes=3 * 1048576, fps=dict(num=30, den=1), frames=120)
    row = cli.clip_row("my-clip", data)
    assert row == dict(name="my-clip", beats=8, bpm=120.0, size="1280x720", codec="hap_q", alpha=True, depth=True,
                       mb=3.0, tags=["a", "b"])
    assert cli.clip_row("bare", {})["size"] == "?"


def test_doctor_reports_checks_and_fails_only_on_required(monkeypatch, capsys):
    rows = [dict(name="Python", ok=True, need="required", detail="3.11"), dict(name="MIDI", ok=False, need="optional", detail="no mido")]
    monkeypatch.setattr(cli, "doctor_checks", lambda library: rows)
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "Python" in out and "MIDI" in out and "optional" in out
    rows.append(dict(name="ffmpeg", ok=False, need="required", detail="not found", fix="install it"))
    assert cli.main(["doctor"]) == 1
    assert "install it" in capsys.readouterr().out
    assert cli.main(["doctor", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_doctor_checks_run_here_and_have_the_right_shape(tmp_path):
    rows = cli.doctor_checks(tmp_path)
    names = [r["name"] for r in rows]
    for want in ("Python", "ffmpeg with Hap", "OpenGL 3.3", "Loop library", "numpy", "moderngl"):
        assert want in names, names
    for r in rows:
        assert set(r) >= {"name", "ok", "need", "detail"} and r["need"] in ("required", "optional") and isinstance(r["ok"], bool), r
    assert next(r for r in rows if r["name"] == "Python")["ok"] is (sys.version_info[:2] >= (3, 11))


def test_run_file_round_trip_and_status_when_nothing_runs(tmp_path, capsys):
    assert cli.read_run(tmp_path) is None
    cli.write_run(tmp_path, port=8770, host="127.0.0.1")
    r = cli.read_run(tmp_path)
    assert r["pid"] == os.getpid() and r["port"] == 8770
    assert cli.alive(r["pid"]) is True
    cli.clear_run(tmp_path)
    assert cli.read_run(tmp_path) is None
    assert cli.main(["status", "--state", str(tmp_path)]) == 1
    assert "not running" in capsys.readouterr().out.lower()


def test_stop_when_nothing_runs_and_a_stale_run_file_is_cleared(tmp_path, capsys):
    assert cli.main(["stop", "--state", str(tmp_path)]) == 0
    assert "not running" in capsys.readouterr().out.lower()
    (tmp_path / cli.RUN_FILE).write_text(json.dumps(dict(pid=2 ** 22 + 12345, port=1, host="x", started=0)), encoding="utf-8")
    assert cli.main(["stop", "--state", str(tmp_path)]) == 0
    assert cli.read_run(tmp_path) is None


def test_a_broken_run_file_is_treated_as_not_running(tmp_path):
    (tmp_path / cli.RUN_FILE).write_text("{not json", encoding="utf-8")
    assert cli.read_run(tmp_path) is None


def test_stop_never_signals_a_process_that_is_not_ours(tmp_path, monkeypatch, capsys):
    """A run file whose pid now belongs to another program (the pid was reused) must not get that program closed."""
    (tmp_path / cli.RUN_FILE).write_text(json.dumps(dict(pid=os.getpid(), port=1, host="x", started=0)), encoding="utf-8")
    hit = []
    monkeypatch.setattr(cli, "is_ours", lambda pid: False)
    monkeypatch.setattr(cli, "_ask_to_close", lambda state, pid, force: hit.append(pid))
    assert cli.main(["stop", "--state", str(tmp_path)]) == 0
    assert hit == [] and cli.read_run(tmp_path) is None


def test_play_option_values_for_state_port_and_host():
    assert cli.play_option(["--state", "S", "--port", "9"], "--state", "d") == "S"
    assert cli.play_option(["--port=9"], "--port", "8770") == "9"
    assert cli.play_option([], "--host", "127.0.0.1") == "127.0.0.1"


def test_test_command_builds_a_pytest_call(monkeypatch):
    got = []
    monkeypatch.setattr(cli, "_pytest", lambda args: got.append(args) or 0)
    cli.main(["test"])
    assert got[-1][:1] == ["-q"] and any(a.endswith("stage") for a in got[-1]) and any(a.endswith("studio") for a in got[-1])
    cli.main(["test", "-k", "soup"])
    assert got[-1][-2:] == ["-k", "soup"]
    cli.main(["test", "tests/studio"])
    assert got[-1] == ["-q", "tests/studio"]


def test_module_entry_point_exists():
    assert (ROOT / "entheoloom" / "__main__.py").is_file() and (ROOT / "entheoloom.cmd").is_file()


def test_a_stop_note_is_answered_once_and_removed(tmp_path):
    import threading
    hit = threading.Event()
    done = cli.watch_for_stop(tmp_path, on_stop=hit.set, every=0.02)
    assert not hit.wait(0.15), "nothing happens until a note appears"
    cli._ask_to_close(tmp_path, os.getpid(), force=False)
    assert hit.wait(3.0)
    assert not (tmp_path / cli.STOP_FILE).exists()
    done.set()


def test_a_watch_that_is_ended_never_fires(tmp_path):
    import threading
    import time
    hit = threading.Event()
    done = cli.watch_for_stop(tmp_path, on_stop=hit.set, every=0.02)
    done.set()
    time.sleep(0.1)
    (tmp_path / cli.STOP_FILE).write_text("1", encoding="utf-8")
    assert not hit.wait(0.2)


def test_stop_asks_politely_then_reports_a_program_that_will_not_close(tmp_path, monkeypatch, capsys):
    (tmp_path / cli.RUN_FILE).write_text(json.dumps(dict(pid=os.getpid(), port=1, host="x", started=0)), encoding="utf-8")
    monkeypatch.setattr(cli, "is_ours", lambda pid: True)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    clock = iter(range(0, 10000, 5))
    monkeypatch.setattr(cli.time, "time", lambda: next(clock))
    ended = []
    monkeypatch.setattr(cli, "_end_now", lambda pid: ended.append(pid))
    assert cli.main(["stop", "--state", str(tmp_path)]) == 1
    assert ended == [] and "--force" in capsys.readouterr().out
    assert not (tmp_path / cli.STOP_FILE).exists(), "the note is not left behind for the next run"
    cli.main(["stop", "--force", "--state", str(tmp_path)])
    assert ended == [os.getpid()]


# ---------------------------------------------------------------- library --set-origin

def _clip(root, slug, **prov):
    from loopkit import library as lib
    from loopkit import sidecar as sc
    p = lib.clip_paths(root, slug)
    p.dir.mkdir(parents=True)
    p.video.write_bytes(b"v")
    sc.save(p.sidecar, sc.new_sidecar(video=p.video_name, width=64, height=48, fps=25, frames=10, beats=4, codec="hap",
                                      tags=["ingest", "imported"], provenance=dict(program="loopkit.ingest", **prov)))
    return p.sidecar


def test_library_set_origin_writes_the_sidecar(tmp_path, capsys):
    from loopkit import sidecar as sc
    side = _clip(tmp_path, "deer-4b")
    assert cli.main(["library", "--library", str(tmp_path), "--set-origin", "deer-4b", "owned",
                     "--credit", "Ada"]) == 0
    d = sc.load(side)
    assert d["provenance"]["origin"] == "owned" and d["provenance"]["credit"] == "Ada" and "owned" in d["tags"]
    assert "owned" in capsys.readouterr().out
    assert cli.main(["library", "--library", str(tmp_path), "--set-origin=deer-4b", "external"]) == 0
    d = sc.load(side)
    assert d["provenance"]["origin"] == "external" and d["provenance"]["credit"] == "Ada"
    assert "owned" not in d["tags"] and "external" in d["tags"]


@pytest.mark.parametrize("argv, why", [(["--set-origin", "deer-4b", "stolen"], "made, owned or external"),
                                       (["--set-origin", "deer-4b"], "made, owned or external"),
                                       (["--set-origin", "nope", "made"], "no clip"),
                                       (["--set-origin", "../deer-4b", "made"], "no clip")])
def test_library_set_origin_refuses_bad_input_and_changes_nothing(tmp_path, capsys, argv, why):
    side = _clip(tmp_path, "deer-4b")
    before = side.read_bytes()
    assert cli.main(["library", "--library", str(tmp_path)] + argv) == 2
    assert why in capsys.readouterr().err
    assert side.read_bytes() == before


def test_the_run_note_holds_the_port_the_panel_really_bound(tmp_path, monkeypatch):
    """Stage falls back to a free port when the asked one is taken (and --port 0 means any): `status` and
    `mcp --local` read the note, so it must name the real port, as a number."""
    import types
    seen = {}
    app = types.ModuleType("stage.app")

    class Srv:
        port = 51234

    def start_server(*a, **k):
        return Srv()

    def main(argv):
        seen["before"] = cli.read_run(tmp_path)
        app.start_server(None, None, None, "127.0.0.1", 8770)
        seen["after"] = cli.read_run(tmp_path)
        return 0
    app.start_server, app.main = start_server, main
    monkeypatch.setitem(sys.modules, "stage.app", app)
    monkeypatch.chdir(tmp_path)
    assert cli._play(["--state", str(tmp_path), "--port", "8770"]) == 0
    assert seen["before"]["port"] == 8770 and seen["before"]["pid"] == os.getpid()
    assert seen["after"]["port"] == 51234 and seen["after"]["host"] == "127.0.0.1" and seen["after"]["pid"] == os.getpid()
    assert seen["after"]["started"] == seen["before"]["started"]
    assert app.start_server is start_server                       # the hook is taken off again
    assert cli.read_run(tmp_path) is None


def test_mcp_help_shows_the_token_form_that_always_works(capsys):
    assert cli.main(["help", "mcp"]) == 0
    out = capsys.readouterr().out
    assert "--token=TOKEN" in out and "--http" in out and "--allow-camera" in out
