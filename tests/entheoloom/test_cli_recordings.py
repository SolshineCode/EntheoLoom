"""`entheoloom recordings`: the recorder's files, newest first, from a terminal."""
import json
import os

from entheoloom import cli


def test_recordings_are_listed_newest_first(tmp_path, capsys):
    folder = tmp_path / "recordings"
    folder.mkdir()
    for i, name in enumerate(("old.mp4", "new.mp4")):
        (folder / name).write_bytes(b"x" * 1048576)
        os.utime(folder / name, (1000 + i, 1000 + i))
    (folder / ".index.json").write_text(json.dumps({"new.mp4": {"secs": 12.0}}), encoding="utf-8")
    assert cli.main(["recordings", "--state", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.index("new.mp4") < out.index("old.mp4") and "12 s" in out and "1.0 MB" in out
    assert cli.main(["recordings", "--state", str(tmp_path), "--last", "1", "--json"]) == 0
    assert [r["name"] for r in json.loads(capsys.readouterr().out)["recordings"]] == ["new.mp4"]


def test_no_recordings_and_a_wrong_number(tmp_path, capsys):
    assert cli.main(["recordings", "--state", str(tmp_path)]) == 0
    assert "No recordings" in capsys.readouterr().out
    assert cli.main(["recordings", "--state", str(tmp_path), "--last", "many"]) == 2
