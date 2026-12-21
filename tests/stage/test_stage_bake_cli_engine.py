"""TDD tests for stage.bake.cli, entheoloom CLI hooks, and stage.engine bake command hook."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from entheoloom import cli as main_cli  # noqa: E402
from stage.bake import cli as bake_cli  # noqa: E402
from stage.bake import queue as bake_queue  # noqa: E402
from stage.bake import recipe, runner  # noqa: E402
from stage.engine import Engine  # noqa: E402
from tests.stage.test_stage_bake_decimate import _build_glb, _make_grid_mesh  # noqa: E402
from tests.stage.test_stage_bake_queue import _fake_frame_renderer, _fake_popen_factory  # noqa: E402


def test_engine_bake_command_validates_and_dispatches_to_handler(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    state = tmp_path / "state"
    state.mkdir()

    eng = Engine(lib, state, autosave_interval=9999.0)
    try:
        # Without a handler attached, bake command is rejected into live errors cleanly (never raises)
        eng.submit({"cmd": "bake", "op": "status"})
        eng.frame(1 / 60)
        assert any(e["cmd"] == "bake" and "not available" in e["error"] for e in eng.live()["errors"])

        # Malformed command is rejected with clear reason even when handler is attached
        seen = []
        eng.bake_command = lambda cmd: seen.append(cmd)
        eng.bake_state = lambda: {"active": True, "total": 3, "pending": 1, "done": 2, "skipped": 0, "failed": 0, "refused_budget": 0}

        eng.submit({"cmd": "bake", "op": "nonsense"})
        eng.frame(1 / 60)
        assert seen == []
        assert any(e["cmd"] == "bake" and "unknown" in e["error"] for e in eng.live()["errors"])

        # Valid enqueue command passes validation and reaches handler
        rec = recipe.model_recipe("temple", camera_move="orbit")
        eng.submit({"cmd": "bake", "op": "enqueue", "recipe": rec.to_dict()})
        eng.frame(1 / 60)
        assert len(seen) == 1
        assert seen[0]["op"] == "enqueue"
        assert eng.live()["bake"]["active"] is True
        assert eng.live()["bake"]["done"] == 2
    finally:
        eng.close()


def test_bake_cli_model_enqueue_run_status_and_decimate_and_pack(tmp_path, monkeypatch, capsys):
    lib = tmp_path / "library"
    (lib / "models").mkdir(parents=True)
    pos, tris, uvs = _make_grid_mesh(14, 14)  # 392 tris
    (lib / "models" / "temple.glb").write_bytes(_build_glb(pos, tris, uvs=uvs))

    # Inject fake renderer & fake popen for GPU-free CLI execution
    def fake_bake_one(rec, lib_root):
        return runner.bake_one(
            rec,
            lib_root,
            frame_renderer=_fake_frame_renderer,
            ffmpeg="fake-ffmpeg",
            has_hap=True,
            popen=_fake_popen_factory(2048),
        )

    monkeypatch.setattr(bake_cli, "_default_bake_fn", lambda: fake_bake_one)

    # 1. Bake model variants via CLI
    rc = bake_cli.main([
        "model", "temple",
        "--moves", "orbit,hero_tilt",
        "--beats", "1",
        "--fps", "6",
        "--size", "64x36",
        "--licence", "CC-BY-4.0",
        "--credit", "Creator X",
        "--library", str(lib),
        "--json",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["done"] == 2 and out["failed"] == 0

    # 2. Check queue status via CLI
    rc = bake_cli.main(["status", "--library", str(lib), "--json"])
    assert rc == 0
    st = json.loads(capsys.readouterr().out)
    assert st["done"] == 2 and st["total"] == 2

    # 3. Decimate .glb via CLI
    dec_out = tmp_path / "temple_lean.glb"
    rc = bake_cli.main([
        "decimate", str(lib / "models" / "temple.glb"), str(dec_out),
        "--max-triangles", "120",
        "--json",
    ])
    assert rc == 0
    dres = json.loads(capsys.readouterr().out)
    assert dres["decimated"] is True and 0 < dres["final_triangles"] <= 120

    # 4. Build Lean Pack & verify it via CLI
    pack_dir = tmp_path / "pack_out"
    baked_slugs = [p.name for p in sorted((lib / "clips").iterdir()) if p.is_dir()]
    rc = bake_cli.main([
        "pack",
        "--library", str(lib),
        "--out", str(pack_dir),
        "--clips", ",".join(baked_slugs),
        "--models", "temple",
        "--max-triangles", "120",
        "--budget-mb", "16",
        "--json",
    ])
    assert rc == 0
    pres = json.loads(capsys.readouterr().out)
    assert pres["ok"] is True and pres["decimated_models"] == 1

    rc = bake_cli.main(["verify-pack", str(pack_dir), "--json"])
    assert rc == 0
    vres = json.loads(capsys.readouterr().out)
    assert vres["ok"] is True and vres["errors"] == []


def test_entheoloom_cli_registers_bake_and_lean_pack_commands(monkeypatch):
    seen = []
    monkeypatch.setattr(main_cli, "_run_target", lambda target, argv: seen.append((target, list(argv))) or 0)
    assert main_cli.main(["bake", "status"]) == 0
    assert seen[-1][0] == "stage.bake.cli"
    assert seen[-1][1][0] == "status"
    assert "--library" in seen[-1][1]

    assert main_cli.main(["lean-pack", "--out", "dist"]) == 0
    assert seen[-1][0] == "stage.bake.cli"
    assert seen[-1][1][0] == "pack"
    assert "--out" in seen[-1][1]


def test_validate_cmd_rejects_path_traversal_and_invalid_models():
    with pytest.raises(ValueError, match="out"):
        bake_cli.validate_cmd({"cmd": "bake", "op": "pack", "out": "../../etc/evil"})
    with pytest.raises(ValueError, match="out"):
        bake_cli.validate_cmd({"cmd": "bake", "op": "pack", "out": "/abs/path"})
    with pytest.raises(ValueError, match="model"):
        bake_cli.validate_cmd({"cmd": "bake", "op": "pack", "out": "venue11_pack", "models": ["../../evil"]})
    with pytest.raises(ValueError, match="shows"):
        bake_cli.validate_cmd({"cmd": "bake", "op": "pack", "out": "venue11_pack", "shows": ["../../secret.json"]})
    with pytest.raises(ValueError, match="themes"):
        bake_cli.validate_cmd({"cmd": "bake", "op": "pack", "out": "venue11_pack", "themes": ["../secret.json"]})
    with pytest.raises(ValueError, match="model"):
        bake_cli.validate_cmd({
            "cmd": "bake", "op": "enqueue",
            "recipe": {"kind": "model", "title": "x", "params": {"model": "../../evil"}},
        })


def test_bake_cli_rejects_negative_zero_nan_and_inf_budgets(tmp_path):
    for argv in (
        ["pack", "--library", str(tmp_path), "--out", str(tmp_path / "p1"), "--budget-mb", "-5"],
        ["pack", "--library", str(tmp_path), "--out", str(tmp_path / "p2"), "--budget-mb", "0"],
        ["pack", "--library", str(tmp_path), "--out", str(tmp_path / "p3"), "--budget-mb", "nan"],
        ["pack", "--library", str(tmp_path), "--out", str(tmp_path / "p4"), "--budget-mb", "inf"],
        ["model", "temple", "--library", str(tmp_path), "--budget-gb", "-2", "--enqueue-only"],
        ["model", "temple", "--library", str(tmp_path), "--budget-gb", "0", "--enqueue-only"],
        ["model", "temple", "--library", str(tmp_path), "--budget-gb", "nan", "--enqueue-only"],
        ["model", "temple", "--library", str(tmp_path), "--budget-gb", "inf", "--enqueue-only"],
    ):
        assert bake_cli.main(argv) == 1, argv


def test_bake_cli_chapter_merges_defaults_and_overrides_for_themed_and_stage_shows(tmp_path, capsys):
    lib = tmp_path / "lib"
    lib.mkdir()
    themed = tmp_path / "themed.json"
    themed.write_text(json.dumps({
        "name": "Forest",
        "theme": "forest",
        "licence": "CC-BY-4.0",
        "chapters": [{
            "name": "Dawn",
            "beats": 8,
            "tags": ["calm"],
            "scenes": [{"beats": 4, "layers": [{"clip_id": "gen:solid"}]}],
        }],
    }), encoding="utf-8")
    stage_show = tmp_path / "stage_show.json"
    stage_show.write_text(json.dumps({
        "show": "LiveSet",
        "layers": [{"blend": "add"}],
        "decks": [{
            "name": "Intro",
            "slots": {"0:0": {"clip": {"id": "gen:solid", "beats": 4}}},
        }],
    }), encoding="utf-8")

    assert bake_cli.main([
        "chapter", str(themed), "--library", str(lib), "--tags", "live", "--enqueue-only", "--json",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["pending"] == 1

    assert bake_cli.main([
        "chapter", str(stage_show), "--library", str(lib), "--licence", "CC0-1.0", "--enqueue-only", "--json",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["pending"] == 2


@pytest.mark.parametrize("extra,expected", [([], [False]), (["--flash-limit"], [True])])
def test_bake_cli_flash_limit_is_opt_in_and_off_by_default(tmp_path, monkeypatch, extra, expected):
    lib = tmp_path / "library"
    (lib / "models").mkdir(parents=True)
    pos, tris, uvs = _make_grid_mesh(4, 4)
    (lib / "models" / "temple.glb").write_bytes(_build_glb(pos, tris, uvs=uvs))
    seen = []

    def fake_bake_one(rec, lib_root, **kw):
        seen.append(bool(kw.get("flash_limit", False)))
        return runner.bake_one(rec, lib_root, frame_renderer=_fake_frame_renderer, ffmpeg="fake-ffmpeg",
                               has_hap=True, popen=_fake_popen_factory(2048))

    monkeypatch.setattr(bake_cli, "_default_bake_fn", lambda: fake_bake_one)
    rc = bake_cli.main(["model", "temple", "--beats", "1", "--fps", "6", "--size", "64x36",
                        "--library", str(lib), "--json", *extra])
    assert rc == 0
    assert seen == expected
