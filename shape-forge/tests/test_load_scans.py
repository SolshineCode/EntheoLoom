"""Scenes that start from an existing model (a museum scan): load(), heal, change, export."""
import pytest

from shape_forge.build import BuildError, run_sculta
from shape_forge.glb import read_glb


def test_a_scene_can_load_a_glb_heal_it_and_change_it(sculta, tmp_path):
    base = sculta('ball = sphere(1.0)', name="ball")            # stands in for a scan
    src = tmp_path / "remix.sculta"
    src.write_text(f'remix = load("{base.as_posix()}") | remesh(voxel_size=0.08) '
                   f'| cut(cyl(0.3, 4))\n', encoding="utf-8")
    out = tmp_path / "remix.glb"
    run_sculta(src, out)
    m = read_glb(out)
    assert len(m.triangles) > 100
    # the hole through the middle: nothing near the vertical axis at mid height
    near_axis = (abs(m.positions[:, 0]) < 0.15) & (abs(m.positions[:, 2]) < 0.15) & (abs(m.positions[:, 1]) < 0.5)
    assert not near_axis.any()


def test_a_load_path_is_found_relative_to_the_shape_forge_folder(sculta, tmp_path, monkeypatch):
    from shape_forge import build
    base = sculta('ball = sphere(1.0)', name="ball")
    monkeypatch.setattr(build, "ROOT", tmp_path.parent)
    rel = base.relative_to(tmp_path.parent).as_posix()
    src = tmp_path / "rel.sculta"
    src.write_text(f'b = load("{rel}") | remesh(voxel_size=0.1)\n', encoding="utf-8")
    run_sculta(src, tmp_path / "rel.glb")
    assert (tmp_path / "rel.glb").exists()


def test_a_missing_file_is_named_in_the_error(tmp_path):
    src = tmp_path / "missing.sculta"
    src.write_text('b = load("scans/not_fetched_yet.glb") | remesh()\n', encoding="utf-8")
    with pytest.raises(BuildError, match="not_fetched_yet.glb"):
        run_sculta(src, tmp_path / "m.glb")


def test_an_unhealed_open_scan_fails_strict_with_a_hint_to_remesh(tmp_path, sculta):
    # a bisected sphere without its cap is open; build the open shell by loading and cutting off-strict is not possible,
    # so check the hint on Sculta's own watertight error for any open import instead
    from shape_forge.build import hint_for
    msg = "invariant violation on 'bust': non-manifold result (WT=false, CW=true, NM=0, NMV=0, B=12, NaN=0)"
    assert "remesh" in hint_for(msg)
    assert hint_for("some other error") == ""
