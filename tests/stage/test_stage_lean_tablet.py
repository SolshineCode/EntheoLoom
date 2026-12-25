"""`entheoloom tablet`, its options, and the tablet package's own folder."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from entheoloom import cli, paths  # noqa: E402
from stage import app  # noqa: E402
from stage.lean import patterns, tablet  # noqa: E402


def test_the_picture_goes_to_the_projector_and_the_page_opens_here(tmp_path, monkeypatch):
    made = []
    monkeypatch.setattr(patterns, "make_library", lambda root, **kw: made.append(root))
    said = []
    a = app.parse_args(tablet.options([], tmp_path, say=said.append, find=lambda: 1))
    assert (a.monitor, a.lean, a.lean_preset, a.touch, a.no_midi, a.host, a.no_browser) == (1, "on", "venue11", True, True, "127.0.0.1", False)
    assert made == [tmp_path] and "projector" in said[0]
    a = app.parse_args(tablet.options(["--phone", "--lean-preset", "lean-generic"], tmp_path, say=said.append, find=lambda: None))
    assert a.windowed and a.host == "0.0.0.0" and a.lean_preset == "lean-generic"


def test_a_library_with_something_in_it_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(patterns, "make_library", lambda *a, **k: 1 / 0)
    (tmp_path / "clips" / "mine").mkdir(parents=True)
    tablet.options([], tmp_path, say=lambda s: None, find=lambda: None)


def test_the_command_exists():
    assert "tablet" in cli.COMMANDS


def test_the_package_keeps_its_things_beside_itself(tmp_path, monkeypatch):
    monkeypatch.delenv("ENTHEOLOOM_DATA", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "profile"))
    root = tmp_path / "EntheoLoom-Tablet" / "program" / "app"
    root.mkdir(parents=True)
    monkeypatch.setattr(paths, "ROOT", root)
    (root / "installed.json").write_text(json.dumps(dict(version="1", data="../../my files")))
    assert paths.data() == tmp_path / "EntheoLoom-Tablet" / "my files" and paths.library().parent == paths.data()
    (root / "installed.json").write_text(json.dumps(dict(version="1")))
    assert paths.data() == tmp_path / "profile" / "EntheoLoom"


def test_the_one_click_check_names_only_things_that_exist():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    text = (root / "lean_tablet_check.cmd").read_text("utf-8")
    doc = (root / "docs" / "LEAN_TABLET.md").read_text("utf-8")
    for part in ("requirements.txt", "tests/stage", "entheoloom.cmd"):
        assert part in text and (root / part).exists()
    for option in ("--update", "--no-tests", "--no-speed"):
        assert option in text and option in doc
    for f in ("stage/lean/budgets.py", "stage/lean/mapping_out.py", "stage/lean/gate.py", "stage/panel/touchmap.js"):
        assert f in doc and (root / f).is_file()
    assert not any(w in text for w in ("git reset", "git clean", "git checkout", "git stash"))      # an update never throws away somebody's work
