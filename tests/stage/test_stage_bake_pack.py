"""TDD tests for stage.bake.pack: Lean Pack bundling, decimation, privacy exclusion, licences, credits, checksums."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from loopkit import library as lk_lib  # noqa: E402
from loopkit import sidecar as lk_sc  # noqa: E402
from stage import meshes  # noqa: E402
from stage.bake import library_entry, pack, recipe  # noqa: E402
from tests.stage.test_stage_bake_decimate import _build_glb, _make_grid_mesh, _png_bytes  # noqa: E402


def _add_baked_clip(lib_root, rec, payload=b"HAPDATA" * 128):
    slug = lk_lib.unique_slug(lib_root, rec.slug_base())
    paths = lk_lib.clip_paths(lib_root, slug, ".mov")
    paths.video.write_bytes(payload)
    sc, _ = library_entry.write_baked_sidecars(
        paths, rec, size=(64, 36), codec="hap", frames=30,
        thumb_frame=np.full((36, 64, 3), 120, dtype=np.uint8),
    )
    return slug, sc["id"]


def _add_plain_clip(lib_root, slug, *, tags=(), origin="made", credit=None, payload=b"CLIP" * 64, private_marker=False):
    paths = lk_lib.clip_paths(lib_root, slug, ".mov")
    paths.dir.mkdir(parents=True, exist_ok=True)
    paths.video.write_bytes(payload)
    paths.thumbnail.write_bytes(b"\xff\xd8\xff\xd9")
    prov = {"program": "loopkit.ingest"}
    prov.update(lk_sc.origin_fields(origin, credit))
    sc = lk_sc.new_sidecar(
        video=paths.video_name, width=64, height=36, fps=30, frames=30, beats=4, codec="hap",
        tags=list(tags), thumbnail=paths.thumbnail_name, provenance=prov,
    )
    lk_sc.save(paths.sidecar, sc)
    if private_marker:
        (paths.dir / ".private").write_text("private\n", encoding="utf-8")
    return slug, sc["id"]


def _add_model(lib_root, name, *, nx=16, ny=16, tex_px=256, credits_meta=None, private_marker=False):
    mdir = lib_root / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    pos, tris, uvs = _make_grid_mesh(nx, ny)
    tex = _png_bytes(tex_px, tex_px) if tex_px else None
    raw = _build_glb(pos, tris, uvs=uvs, tex_bytes=tex)
    p = mdir / f"{name}.glb"
    p.write_bytes(raw)
    if credits_meta is not None:
        (mdir / f"{name}.credits.json").write_text(json.dumps(credits_meta, indent=2), encoding="utf-8")
    if private_marker:
        (mdir / f"{name}.private").write_text("private\n", encoding="utf-8")
    return p


def test_build_pack_bundles_clips_decimated_models_skins_credits_shows_and_verifies_checksums(tmp_path):
    lib_root = tmp_path / "library"
    lib_root.mkdir()
    skin_slug, skin_id = _add_plain_clip(lib_root, "neon-skin", tags=["neon"], origin="owned", credit="Skin Artist")
    baked_rec = recipe.model_recipe(
        "temple",
        skin=skin_id,
        camera_move="orbit",
        licence="CC-BY-NC-4.0",
        credits=[{"asset": "model:temple", "author": "Temple Creator", "licence": "CC-BY-NC-4.0"}],
    )
    baked_slug, baked_id = _add_baked_clip(lib_root, baked_rec)
    _add_model(
        lib_root,
        "temple",
        nx=16,
        ny=16,  # 512 triangles -> will be decimated to <= 120
        tex_px=256,  # will be resized to <= 64
        credits_meta={"licence": "CC-BY-NC-4.0", "entries": [{"asset": "model:temple", "author": "Temple Creator", "licence": "CC-BY-NC-4.0"}]},
    )

    show_path = tmp_path / "shows" / "main_set.json"
    show_path.parent.mkdir()
    show_path.write_text(json.dumps({
        "format": "stage-comp",
        "version": 1,
        "decks": [{"name": "Main", "slots": {"0:0": {"clip": {"id": baked_id}}, "1:0": {"clip": {"id": "model:temple"}, "skin": {"id": skin_id}}}}],
    }), encoding="utf-8")

    theme_path = tmp_path / "themes" / "cosmic.json"
    theme_path.parent.mkdir()
    theme_path.write_text(json.dumps({"theme": "cosmic", "chapters": []}), encoding="utf-8")

    out_dir = tmp_path / "lean_pack"
    res = pack.build_pack(
        lib_root,
        out_dir,
        shows=[show_path],
        themes=[theme_path],
        budget_bytes=10 * 1024 * 1024,
        max_triangles=120,
        max_texture_px=64,
    )

    assert res.ok is True
    assert res.total_bytes <= 10 * 1024 * 1024
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "CREDITS.json").is_file()
    assert (out_dir / "CREDITS.txt").is_file()
    assert (out_dir / "shows" / "main_set.json").is_file()
    assert (out_dir / "themes" / "cosmic.json").is_file()

    # Decimated model in pack meets triangle budget and keeps skin UVs
    packed_glb = out_dir / "library" / "models" / "temple.glb"
    assert packed_glb.is_file()
    m = meshes.load_glb(packed_glb)
    assert 0 < m.triangles <= 120
    assert m.uvs is not None
    assert (out_dir / "library" / "models" / "temple.credits.json").is_file()

    # Baked clip + skin + their credits sidecars are packed
    assert (out_dir / "library" / "clips" / baked_slug / f"{baked_slug}.mov").is_file()
    assert (out_dir / "library" / "clips" / baked_slug / f"{baked_slug}.credits.json").is_file()
    assert (out_dir / "library" / "clips" / skin_slug / f"{skin_slug}.mov").is_file()
    assert (out_dir / "library" / "clips" / skin_slug / f"{skin_slug}.credits.json").is_file()

    # Manifest marks non-commercial / non-CC0 assets and carries checksums
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "entheoloom-lean-pack"
    assert manifest["summary"]["non_commercial_assets"] >= 2
    assert manifest["summary"]["non_cc0_assets"] >= 2
    temple_asset = next(a for a in manifest["assets"] if a["id"] == "model:temple")
    assert temple_asset["non_commercial"] is True
    assert temple_asset["non_cc0"] is True
    assert temple_asset["credits_file"] == "library/models/temple.credits.json"

    # Pack-level CREDITS.txt includes attributions and no local absolute paths
    credits_txt = (out_dir / "CREDITS.txt").read_text(encoding="utf-8")
    assert "Temple Creator" in credits_txt
    assert "Skin Artist" in credits_txt
    assert str(tmp_path) not in credits_txt
    assert str(tmp_path) not in (out_dir / "manifest.json").read_text(encoding="utf-8")

    # Verify checksums pass cleanly, and tampering is detected
    ver = pack.verify_pack(out_dir)
    assert ver.ok is True and not ver.errors and ver.checked_files == len(manifest["files"])

    packed_glb.write_bytes(packed_glb.read_bytes() + b"tamper")
    ver_bad = pack.verify_pack(out_dir)
    assert ver_bad.ok is False and len(ver_bad.errors) >= 1


def test_build_pack_never_includes_private_clips_models_shows_or_themes(tmp_path):
    lib_root = tmp_path / "library"
    lib_root.mkdir()
    pub_slug, _ = _add_plain_clip(lib_root, "public-loop", tags=["calm"], origin="made")
    priv_tag_slug, priv_tag_id = _add_plain_clip(lib_root, "secret-tagged", tags=["private", "calm"])
    priv_dot_slug, _ = _add_plain_clip(lib_root, "secret-dotfile", private_marker=True)
    priv_baked_rec = recipe.model_recipe("secret_model", private=True)
    priv_baked_slug, _ = _add_baked_clip(lib_root, priv_baked_rec)

    _add_model(lib_root, "pub_model", nx=4, ny=4, tex_px=None)
    _add_model(lib_root, "priv_dot_model", nx=4, ny=4, tex_px=None, private_marker=True)
    _add_model(lib_root, "priv_meta_model", nx=4, ny=4, tex_px=None, credits_meta={"private": True})

    # Also test privacy.json in library root
    _add_plain_clip(lib_root, "listed-private")
    (lib_root / "privacy.json").write_text(json.dumps({"private": ["listed-private"]}), encoding="utf-8")

    # Private show file and public show referencing a private clip
    priv_show = tmp_path / "private_show.json"
    priv_show.write_text(json.dumps({"private": True, "decks": []}), encoding="utf-8")
    pub_show = tmp_path / "public_show.json"
    pub_show.write_text(json.dumps({
        "format": "stage-comp",
        "version": 1,
        "decks": [{"name": "D", "slots": {"0:0": {"clip": {"id": priv_tag_id}}}}],
    }), encoding="utf-8")

    out_dir = tmp_path / "out_pack"
    res = pack.build_pack(
        lib_root,
        out_dir,
        clips=[pub_slug, priv_tag_slug, priv_dot_slug, priv_baked_slug, "listed-private"],
        models=["pub_model", "priv_dot_model", "priv_meta_model"],
        shows=[priv_show, pub_show],
    )
    assert res.ok is True
    # Only public assets exist in the output pack
    assert (out_dir / "library" / "clips" / pub_slug).is_dir()
    assert (out_dir / "library" / "models" / "pub_model.glb").is_file()
    assert (out_dir / "shows" / "public_show.json").is_file()

    # None of the private assets exist in the pack or manifest
    for bad in (priv_tag_slug, priv_dot_slug, priv_baked_slug, "listed-private"):
        assert not (out_dir / "library" / "clips" / bad).exists()
    assert not (out_dir / "library" / "models" / "priv_dot_model.glb").exists()
    assert not (out_dir / "library" / "models" / "priv_meta_model.glb").exists()
    assert not (out_dir / "shows" / "private_show.json").exists()

    manifest_text = (out_dir / "manifest.json").read_text(encoding="utf-8")
    for secret in (priv_tag_slug, priv_dot_slug, priv_baked_slug, "listed-private", "priv_dot_model", "priv_meta_model", "private_show"):
        assert secret not in manifest_text
    assert len(res.excluded_private) >= 7


def test_build_pack_refuses_cleanly_when_over_budget(tmp_path):
    lib_root = tmp_path / "library"
    lib_root.mkdir()
    slug, _ = _add_plain_clip(lib_root, "big-clip", payload=b"X" * (200 * 1024))
    out_dir = tmp_path / "tiny_pack"
    with pytest.raises(pack.PackBudgetError, match="budget"):
        pack.build_pack(lib_root, out_dir, clips=[slug], budget_bytes=32 * 1024)
    assert not (out_dir / "manifest.json").exists()


def test_build_pack_excludes_clip_tagged_private_in_stage_library_db(tmp_path):
    from stage import library as stage_lib

    lib_root = tmp_path / "library"
    lib_root.mkdir()
    slug, cid = _add_plain_clip(lib_root, "user-private-clip", tags=["calm"])
    with stage_lib.Library(lib_root) as lib:
        lib.rescan()
        lib.set_user(cid, add_tags=["private"])

    out_dir = tmp_path / "pack_out"
    res = pack.build_pack(lib_root, out_dir, clips=[slug])
    assert res.ok is True
    assert not (out_dir / "library" / "clips" / slug).exists()
    assert f"clip:{slug}" in res.excluded_private


def test_build_pack_rejects_model_path_traversal_and_library_wipe(tmp_path):
    lib_root = tmp_path / "library"
    (lib_root / "models").mkdir(parents=True)
    pos, tris, uvs = _make_grid_mesh(4, 4)
    (tmp_path / "outside.glb").write_bytes(_build_glb(pos, tris, uvs=uvs))
    (lib_root / "keep.txt").write_text("keep", encoding="utf-8")

    # Model traversal without "model:" prefix must be rejected
    with pytest.raises(ValueError, match="model"):
        pack.build_pack(lib_root, tmp_path / "pack_out", models=["../../outside"])

    # Output directory equal to or ancestor of library_root must be refused before rmtree
    with pytest.raises(ValueError, match="out_dir"):
        pack.build_pack(lib_root, lib_root)
    with pytest.raises(ValueError, match="out_dir"):
        pack.build_pack(lib_root, tmp_path)
    assert (lib_root / "keep.txt").is_file()


def test_build_pack_excludes_sqlite_private_clip_when_path_has_hash(tmp_path):
    from stage import library as stage_lib

    lib_root = tmp_path / "my#library"
    lib_root.mkdir()
    slug, cid = _add_plain_clip(lib_root, "hash-private-clip", tags=["calm"])
    with stage_lib.Library(lib_root) as lib:
        lib.rescan()
        lib.set_user(cid, add_tags=["private"])

    out_dir = tmp_path / "pack_hash"
    res = pack.build_pack(lib_root, out_dir, clips=[slug])
    assert res.ok is True
    assert not (out_dir / "library" / "clips" / slug).exists()
    assert f"clip:{slug}" in res.excluded_private


def test_build_pack_disambiguates_duplicate_show_basenames_and_verifies(tmp_path):
    lib_root = tmp_path / "library"
    lib_root.mkdir()
    s1 = tmp_path / "a" / "show.json"
    s2 = tmp_path / "b" / "show.json"
    s1.parent.mkdir()
    s2.parent.mkdir()
    s1.write_text(json.dumps({"decks": []}), encoding="utf-8")
    s2.write_text(json.dumps({"decks": [], "note": "second"}), encoding="utf-8")

    out_dir = tmp_path / "dup_pack"
    res = pack.build_pack(lib_root, out_dir, shows=[s1, s2])
    assert res.ok is True
    ver = pack.verify_pack(out_dir)
    assert ver.ok is True and ver.errors == ()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    show_paths = [f["path"] for f in manifest["files"] if f["kind"] == "show"]
    assert len(show_paths) == 2 and len(set(show_paths)) == 2


def test_verify_pack_handles_null_byte_duplicate_paths_and_bool_budget(tmp_path):
    pdir = tmp_path / "bad_pack"
    pdir.mkdir()
    (pdir / "a.txt").write_bytes(b"ok")
    sha = pack._sha256_bytes(b"ok")
    (pdir / "manifest.json").write_text(json.dumps({
        "format": pack.PACK_FORMAT,
        "budget_bytes": True,
        "files": [
            {"path": "bad\x00name", "bytes": 0, "sha256": "x"},
            {"path": "a.txt", "bytes": 2, "sha256": sha},
            {"path": "a.txt", "bytes": 2, "sha256": sha},
        ],
    }), encoding="utf-8")
    ver = pack.verify_pack(pdir)
    assert ver.ok is False
    assert any("unsafe" in e for e in ver.errors)
    assert any("duplicate" in e for e in ver.errors)
    assert any("budget" in e for e in ver.errors)


def test_build_pack_skips_thumbnail_escaping_clip_dir(tmp_path, monkeypatch):
    lib_root = tmp_path / "library"
    lib_root.mkdir()
    outside = tmp_path / "outside_secret.jpg"
    outside.write_bytes(b"SECRET-THUMB")
    slug, _ = _add_plain_clip(lib_root, "thumb-escape")
    clip_dir = lib_root / "clips" / slug
    thumb = clip_dir / f"{slug}.jpg"
    thumb.write_bytes(b"ok")

    # Simulate a symlinked thumbnail resolving outside clip_dir (works even without Windows symlink privilege)
    orig_resolve = Path.resolve
    def fake_resolve(self, *a, **kw):
        if self == thumb:
            return orig_resolve(outside, *a, **kw)
        return orig_resolve(self, *a, **kw)
    monkeypatch.setattr(Path, "resolve", fake_resolve)

    out_dir = tmp_path / "thumb_pack"
    res = pack.build_pack(lib_root, out_dir, clips=[slug])
    assert res.ok is True
    assert not (out_dir / "library" / "clips" / slug / f"{slug}.jpg").exists()
    assert any("thumbnail" in w.lower() for w in res.warnings)
