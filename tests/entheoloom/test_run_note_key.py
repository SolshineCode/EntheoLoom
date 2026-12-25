"""The panel's key in the note of a running show: who can read it, when it goes away, and that nothing shows it.

There is one note (entheoloom.run.json) for `status`, `stop`, a second start of the installed program and `ctl`."""
import json
import os
import subprocess
import sys
import threading
import types

import pytest

from entheoloom import cli, paths, private

KEY = "sEcReT-key_0123456789"


def address(key=KEY, port=51234):
    return f"http://127.0.0.1:{port}/?k={key}"


def readers(path):
    """The accounts in a Windows file's access list, and whether any right came from the folder."""
    out = subprocess.run(["icacls", str(path)], capture_output=True, text=True, timeout=30).stdout
    lines = [x for x in out.replace(str(path), "").splitlines() if ":" in x and "(" in x]
    return [x.split(":(")[0].strip().lower() for x in lines], "(I)" in out


def test_only_this_person_can_read_the_note(tmp_path):
    cli.write_run(tmp_path, port=51234, host="127.0.0.1", url=address())
    note = tmp_path / cli.RUN_FILE
    assert cli.panel_key(cli.read_run(tmp_path)) == KEY
    if os.name == "nt":
        who, from_folder = readers(note)
        me = subprocess.run(["whoami"], capture_output=True, text=True, timeout=30).stdout.strip().lower()
        assert me in who and len(who) == 2 and not from_folder, who          # this person and the system, nobody else
    else:
        assert note.stat().st_mode & 0o077 == 0


def test_an_open_note_from_before_does_not_keep_its_rights(tmp_path):
    cli.write_run(tmp_path, port=8770, host="127.0.0.1")                     # no key yet: an ordinary file
    test_only_this_person_can_read_the_note(tmp_path)


def test_nothing_is_left_beside_the_note(tmp_path):
    for i in range(3):
        cli.write_run(tmp_path, port=1, host="127.0.0.1", url=address(f"k{i}"))
    assert [p.name for p in tmp_path.iterdir()] == [cli.RUN_FILE]
    (tmp_path / (cli.RUN_FILE + private.PART)).write_text(KEY)               # a run that was cut off while it wrote
    cli.clear_run(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_reader_at_that_moment_does_not_keep_the_old_key_there(tmp_path):
    cli.write_run(tmp_path, port=1, host="127.0.0.1", url=address("old"))
    f = open(tmp_path / cli.RUN_FILE, "rb")
    t = threading.Timer(0.1, f.close)
    t.start()
    cli.write_run(tmp_path, port=1, host="127.0.0.1", url=address("new"))
    t.join()
    assert cli.panel_key(cli.read_run(tmp_path)) == "new"


def test_where_the_note_cannot_be_closed_the_key_is_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(private, "write", lambda path, text: False)
    cli.write_run(tmp_path, port=5, host="127.0.0.1", url=address())
    assert cli.read_run(tmp_path)["port"] == 5 and KEY not in (tmp_path / cli.RUN_FILE).read_text()
    monkeypatch.setattr(paths, "installed", lambda: {})                      # there a second start needs the address
    cli.write_run(tmp_path, port=5, host="127.0.0.1", url=address())
    assert cli.panel_key(cli.read_run(tmp_path)) == KEY


def test_a_failed_write_leaves_no_file_with_the_key(tmp_path, monkeypatch):
    def no(a, b):
        raise PermissionError("in use")
    monkeypatch.setattr(private.os, "replace", no)
    monkeypatch.setattr(private, "_REPLACE_TRIES", 2)
    assert private.write(tmp_path / "x.json", KEY) is False
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def show(tmp_path, monkeypatch):
    """`entheoloom play` with a stand-in for Stage. `during(srv, kwargs)` runs while the show plays."""
    app = types.ModuleType("stage.app")

    class Srv:
        port, key = 51234, KEY

        @property
        def local_url(self):
            return address(self.key)

    def play(during, **given):
        def start_server(*a, **k):
            app.given = k
            return Srv()

        def main(argv):
            during(app.start_server(None, None, None, "127.0.0.1", 8770, **given), app)
            return 0
        app.start_server, app.main = start_server, main
        monkeypatch.setitem(sys.modules, "stage.app", app)
        monkeypatch.chdir(tmp_path)
        return cli._play(["--state", str(tmp_path)])
    return play


def test_the_key_is_there_while_the_show_runs_renewed_with_the_panel_and_gone_after(show, tmp_path):
    seen, told = [], []

    def during(srv, app):
        seen.append(cli.panel_key(cli.read_run(tmp_path)))
        srv.key = "renewed"
        app.given["on_token_rotated"](srv)
        seen.append(cli.panel_key(cli.read_run(tmp_path)))
        assert KEY not in (tmp_path / cli.RUN_FILE).read_text()
        show.late = app.given["on_token_rotated"], srv
    assert show(during, on_token_rotated=told.append) == 0
    assert seen == [KEY, "renewed"] and len(told) == 1
    assert not (tmp_path / cli.RUN_FILE).exists()
    show.late[0](show.late[1])                                               # a renewal that lands after the end
    assert not (tmp_path / cli.RUN_FILE).exists()


def test_the_key_goes_when_the_show_ends_with_an_error(show, tmp_path):
    def during(srv, app):
        raise RuntimeError("the picture broke")
    with pytest.raises(RuntimeError):
        show(during)
    assert not (tmp_path / cli.RUN_FILE).exists()


def test_a_note_left_by_a_crash_is_removed_by_the_next_command(tmp_path, capsys):
    (tmp_path / cli.RUN_FILE).write_text(json.dumps(dict(pid=2 ** 22 + 12345, port=1, host="x", started=0, url=address())))
    assert cli.main(["status", "--state", str(tmp_path), "--json"]) == 1
    assert not (tmp_path / cli.RUN_FILE).exists() and KEY not in capsys.readouterr().out


def test_status_and_a_second_start_never_show_the_key(tmp_path, monkeypatch, capsys):
    note = dict(pid=1, port=51234, host="127.0.0.1", started=0.0, url=address())
    monkeypatch.setattr(cli, "_running", lambda state: (dict(note), True))
    assert cli.main(["status", "--state", str(tmp_path), "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["running"] is True and d["port"] == 51234 and "url" not in d
    cli.main(["status", "--state", str(tmp_path)])
    cli.main(["play", "--state", str(tmp_path)])
    out = capsys.readouterr()
    assert KEY not in out.out + out.err


def test_git_never_takes_the_note_wherever_the_state_folder_is():
    r = subprocess.run(["git", "check-ignore", "-q", "my_state/" + cli.RUN_FILE], cwd=str(cli.ROOT))
    if r.returncode == 128:
        pytest.skip("not a git checkout")
    assert r.returncode == 0


@pytest.mark.parametrize("note", [None, {}, dict(url=None), dict(url=5), dict(url="http://127.0.0.1:1/"), dict(url="http://[")])
def test_a_note_without_a_key_gives_none(note):
    assert cli.panel_key(note) is None
