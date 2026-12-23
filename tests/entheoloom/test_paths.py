"""entheoloom.paths: where things live in a git checkout (exactly as before) and in the installed Windows program."""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from entheoloom import cli, paths  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """A pretend installed program: <prog>/app with the marker, <prog>/ffmpeg/bin, and the user's data elsewhere."""
    root = tmp_path / "Programs" / "EntheoLoom" / "app"
    (root.parent / "ffmpeg" / "bin").mkdir(parents=True)
    root.mkdir()
    (root / "installed.json").write_text(json.dumps(dict(version="1.2.3", commit="abc", ffmpeg="../ffmpeg/bin")), encoding="utf-8")
    monkeypatch.setattr(paths, "ROOT", root)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    monkeypatch.delenv("ENTHEOLOOM_DATA", raising=False)
    monkeypatch.setenv("PATH", "C:\\somewhere")
    return root


def test_a_checkout_keeps_everything_where_it_was(monkeypatch):
    monkeypatch.setenv("ENTHEOLOOM_DATA", "Z:\\elsewhere")                 # only the installed program looks at this
    before = os.environ["PATH"]
    assert paths.installed() is None
    assert paths.library() == ROOT / "library" == cli.default_library()
    assert paths.state() == ROOT / "stage_state" == cli.default_state()
    assert paths.work() == ROOT
    paths.prepare()
    assert os.environ["PATH"] == before


def test_no_marker_is_ever_committed():
    assert not (ROOT / "installed.json").exists()


def test_the_installed_program_keeps_user_data_outside_its_own_folder(installed, tmp_path):
    data = tmp_path / "Local" / "EntheoLoom"
    assert paths.installed()["version"] == "1.2.3"
    assert paths.library() == data / "library" and paths.state() == data / "state" and paths.logs() == data / "logs"
    assert cli.default_library() == data / "library" and cli.default_state() == data / "state"
    for p in (paths.library(), paths.state(), paths.logs(), paths.work()):
        assert installed.parent not in p.parents


def test_prepare_makes_the_folders_and_finds_the_bundled_ffmpeg_first(installed, tmp_path):
    paths.prepare()
    assert paths.library().is_dir() and paths.state().is_dir() and paths.logs().is_dir()
    first, rest = os.environ["PATH"].split(os.pathsep, 1)
    assert Path(first) == installed.parent / "ffmpeg" / "bin" and rest == "C:\\somewhere"
    paths.prepare()                                                        # twice adds it once
    assert os.environ["PATH"].count("ffmpeg") == 1


def test_the_data_folder_can_be_named(installed, tmp_path, monkeypatch):
    monkeypatch.setenv("ENTHEOLOOM_DATA", str(tmp_path / "usb"))
    assert paths.library() == tmp_path / "usb" / "library"


def test_a_damaged_marker_still_counts_as_installed(installed):
    (installed / "installed.json").write_text("{oops", encoding="utf-8")
    assert paths.installed() == {}
    assert paths.library() != installed / "library"


def test_stage_uses_the_same_folders(installed):
    from stage import app
    a = app.parse_args([])
    assert Path(a.library) == paths.library() and Path(a.state) == paths.state()


def test_doctor_in_the_installed_program_never_says_pip(installed, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_has_module", lambda mod: mod not in ("moderngl", "snappy", "torch"))
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    cli.cmd_doctor([])
    out = capsys.readouterr().out
    assert "pip install" not in out and "PATH" not in out
    assert "setup file again" in out


def test_version_says_where_the_users_files_are(installed, capsys):
    cli.main(["version"])
    out = capsys.readouterr().out
    assert "1.2.3" in out and str(paths.library()) in out


def test_the_run_note_carries_the_panel_address_only_in_the_installed_program(tmp_path):
    cli.write_run(tmp_path, port=1, host="127.0.0.1")
    assert "url" not in cli.read_run(tmp_path)
    cli.write_run(tmp_path, port=1, host="127.0.0.1", url="http://127.0.0.1:1/?k=x")
    assert cli.read_run(tmp_path)["url"].endswith("k=x")
