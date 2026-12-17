"""shape-forge finds EntheoLoom's own model reader, to check that Stage accepts what it builds."""
from shape_forge import entheoloom


def _fake_stage(folder):
    (folder / "stage").mkdir(parents=True)
    (folder / "stage" / "meshes.py").write_text("", encoding="utf-8")
    return folder


def test_inside_the_entheoloom_repository_the_parent_folder_is_used(tmp_path, monkeypatch):
    repo = _fake_stage(tmp_path / "EntheoLoom-checkout")
    monkeypatch.setattr(entheoloom, "ROOT", repo / "shape-forge")
    monkeypatch.delenv("ENTHEOLOOM", raising=False)
    assert entheoloom.root() == repo


def test_the_environment_variable_wins(tmp_path, monkeypatch):
    _fake_stage(tmp_path / "parent")
    other = _fake_stage(tmp_path / "other")
    monkeypatch.setattr(entheoloom, "ROOT", tmp_path / "parent" / "shape-forge")
    monkeypatch.setenv("ENTHEOLOOM", str(other))
    assert entheoloom.root() == other


def test_a_standalone_checkout_beside_entheoloom_still_works(tmp_path, monkeypatch):
    side = _fake_stage(tmp_path / "EntheoLoom")
    monkeypatch.setattr(entheoloom, "ROOT", tmp_path / "shape-forge")
    monkeypatch.delenv("ENTHEOLOOM", raising=False)
    assert entheoloom.root() == side
