"""`entheoloom lean status` and `entheoloom lean check`: read-only views of Lean Mode's budgets and capability gate
for the library (and a Lean pack), and `entheoloom lean-pack verify DIR`. Nothing here changes Lean behaviour."""
import json
import uuid

from entheoloom import cli
from loopkit import library as lk_lib
from loopkit import sidecar as lk_sc
from stage.settings import Settings


def make_clip(root, slug, w=64, h=48, frames=48, tags=("x",)):
    p = lk_lib.clip_paths(root, slug)
    p.dir.mkdir(parents=True, exist_ok=True)
    p.video.write_bytes(b"not really a video")
    p.thumbnail.write_bytes(b"not really a jpeg")
    data = lk_sc.new_sidecar(video=p.video_name, width=w, height=h, fps={"num": 30, "den": 1}, frames=frames,
                             beats=8, codec="hap", tags=list(tags), thumbnail=p.thumbnail_name, id=str(uuid.uuid4()),
                             palette=["#112233"], provenance={"program": "loopkit.ingest", "source_name": None})
    lk_sc.save(p.sidecar, data)


def lib_with_a_big_clip(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    make_clip(root, "small-loop")
    make_clip(root, "huge-loop", w=3840, h=2160, frames=480)
    return root


def test_status_shows_the_preset_budgets_features_and_clip_verdicts(tmp_path, capsys):
    lib = lib_with_a_big_clip(tmp_path)
    assert cli.main(["lean", "status", "--library", str(lib), "--state", str(tmp_path / "st")]) == 0
    out = capsys.readouterr().out
    assert "venue11" in out and "854x480" in out
    assert "recording" in out and "midi" in out                    # what Lean switches off is named
    assert "huge-loop" in out and "baked-only" in out
    assert "1 live-ok" in out


def test_status_json_is_a_program_readable_view(tmp_path, capsys):
    lib = lib_with_a_big_clip(tmp_path)
    assert cli.main(["lean", "status", "--library", str(lib), "--state", str(tmp_path / "st"), "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["checked_preset"] == "venue11" and d["saved"] is None
    costs = {c["slug"]: c["cost"] for c in d["clips"]}
    assert costs == {"small-loop": "live-ok", "huge-loop": "baked-only"}
    assert d["features"]["recording"]["state"] == "OFF" and d["features"]["flash_limit"]["state"] == "ON"
    assert d["budgets"]["fps_cap"] == 30


def test_status_reads_the_saved_setting_and_writes_nothing(tmp_path, capsys):
    lib = lib_with_a_big_clip(tmp_path)
    st = tmp_path / "st"
    Settings(st / "settings.json").update(lean=dict(mode="on", preset="lean-generic"))
    before = (st / "settings.json").read_bytes()
    assert cli.main(["lean", "status", "--library", str(lib), "--state", str(st), "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["saved"]["preset"] == "lean-generic" and d["checked_preset"] == "lean-generic"
    assert (st / "settings.json").read_bytes() == before


def test_status_with_a_named_preset(tmp_path, capsys):
    lib = lib_with_a_big_clip(tmp_path)
    assert cli.main(["lean", "status", "--preset", "lean-generic", "--library", str(lib), "--state", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["checked_preset"] == "lean-generic"


def test_check_fails_when_something_needs_baking(tmp_path, capsys):
    lib = lib_with_a_big_clip(tmp_path)
    assert cli.main(["lean", "check", "--library", str(lib)]) == 1
    out = capsys.readouterr().out
    assert "huge-loop" in out and "entheoloom bake" in out


def test_check_passes_a_library_that_fits(tmp_path, capsys):
    root = tmp_path / "lib"
    root.mkdir()
    make_clip(root, "small-loop")
    assert cli.main(["lean", "check", "--library", str(root)]) == 0
    assert "fits venue11" in capsys.readouterr().out


def test_check_of_a_pack_verifies_it_and_gates_its_clips(tmp_path, capsys, monkeypatch):
    from stage.bake import pack as _pack
    pack = tmp_path / "pack"
    make_clip(pack / "library", "small-loop")
    monkeypatch.setattr(_pack, "verify_pack", lambda d: _pack.VerifyResult(ok=False, errors=["missing file: x"],
                                                                            checked_files=1, total_bytes=10))
    assert cli.main(["lean", "check", "--pack", str(pack), "--json"]) == 1
    d = json.loads(capsys.readouterr().out)
    assert d["pack"]["ok"] is False and d["pack"]["errors"] == ["missing file: x"]
    assert [c["slug"] for c in d["clips"]] == ["small-loop"]


def test_unknown_lean_subcommand_or_preset_is_a_usage_error(tmp_path, capsys):
    assert cli.main(["lean"]) == 2
    assert cli.main(["lean", "nonsense"]) == 2
    assert cli.main(["lean", "status", "--preset", "nonsense", "--library", str(tmp_path)]) == 2


def test_lean_pack_verify_goes_to_verify_pack(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_run_target", lambda target, argv: seen.append((target, list(argv))) or 0)
    assert cli.main(["lean-pack", "verify", "D:/pack"]) == 0
    assert seen == [("stage.bake.cli", ["verify-pack", "D:/pack"])]
