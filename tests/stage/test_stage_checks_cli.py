"""entheoloom check: the same checks from the command line, with plain exit codes."""
from entheoloom import cli


def test_what_is_asked_is_checked_and_the_exit_code_says_how_it_stands(monkeypatch, tmp_path, capsys):
    from stage import filecheck, speedcheck
    monkeypatch.setattr(filecheck, "flicker", lambda p: dict(state="stop", words=f"{p} flashes."))
    monkeypatch.setattr(filecheck, "sound", lambda p: dict(state="good", words="no holes."))
    monkeypatch.setattr(speedcheck, "run", lambda state, say: dict(state="look", words="It falls to 52.", parts=[dict(words="The map alone: holds.")]))
    assert cli.cmd_check(["flicker", "a.mp4"]) == 4 and "a.mp4 flashes" in capsys.readouterr().out
    assert cli.cmd_check(["sound", "a.mp4"]) == 0
    assert cli.cmd_check(["speed", "--state", str(tmp_path)]) == 3 and "52" in capsys.readouterr().out
    for wrong in ([], ["fly"], ["flicker"], ["sound", "a", "b"]):
        assert cli.cmd_check(wrong) == 2
    monkeypatch.setattr(filecheck, "flicker", lambda p: (_ for _ in ()).throw(ValueError("there is no such file: x")))
    assert cli.cmd_check(["flicker", "x"]) == 1 and "no such file" in capsys.readouterr().err


def test_the_picture_is_compared_with_stages_own_scan(monkeypatch, tmp_path):
    from stage.engine import _scan_home
    from stage.rig import __main__ as rig
    got = []
    monkeypatch.setattr(rig, "main", lambda argv: got.append(argv) or 0)
    assert cli.cmd_check(["picture", "--state", str(tmp_path), "--display", "1", "--camera", "0"]) == 0 and got[-1] == ["picture", "--display", "1", "--camera", "0"]
    f = _scan_home(tmp_path) / "scan"
    f.mkdir(parents=True)
    (f / "decode.npz").write_bytes(b"x")
    cli.cmd_check(["picture", "--state", str(tmp_path)])
    assert got[-1] == ["picture", "--base", str(f)]
