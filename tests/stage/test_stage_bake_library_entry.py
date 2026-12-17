"""TDD tests for stage.bake.library_entry: baked sidecars, credits sidecar, Library & ShowPilot integration."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from loopkit import library as lk_lib  # noqa: E402
from stage import library as stage_lib  # noqa: E402
from stage import showpilot  # noqa: E402
from stage.bake import library_entry, recipe  # noqa: E402


def _dummy_frame(w=64, h=36, rgb=(220, 60, 140)):
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :] = rgb
    return arr


def test_write_baked_sidecars_indexes_cleanly_in_loopkit_and_stage_library(tmp_path):
    r = recipe.model_recipe(
        "sacred_temple",
        camera_move="orbit",
        title="Sacred Temple",
        tags=["neon", "gold"],
        licence="CC-BY-NC-4.0",
        licence_notes="Attribution required, non-commercial use only",
        credits=[{"asset": "model:sacred_temple", "author": "Artist One", "source": "https://example.invalid/m", "licence": "CC-BY-NC-4.0"}],
        origin="external",
    )
    slug = lk_lib.unique_slug(tmp_path, r.slug_base())
    paths = lk_lib.clip_paths(tmp_path, slug, ".mov")
    paths.video.write_bytes(b"fake hap video bytes")

    sc_data, credits_path = library_entry.write_baked_sidecars(
        paths,
        r,
        size=(852, 480),
        codec="hap",
        frames=120,
        seam_info={"metric": "mad_lowres_v1", "score": 0.5, "accel": 0.4, "stall": False},
        thumb_frame=_dummy_frame(),
    )

    # Loopkit scan reports zero errors and zero warnings
    scan = lk_lib.scan(tmp_path)
    assert scan.errors == [] and scan.warnings == []
    assert len(scan.clips) == 1
    assert scan.clips[0].slug == slug

    # Thumbnail exists and is a valid JPEG
    assert paths.thumbnail.is_file()
    img = Image.open(paths.thumbnail)
    assert img.width == library_entry.THUMB_W

    # Credits sidecar exists beside the clip, NOT burned into pixels
    assert credits_path.is_file()
    assert credits_path.name == f"{slug}.credits.json"
    cr = json.loads(credits_path.read_text(encoding="utf-8"))
    assert cr["format"] == "entheoloom-credits"
    assert cr["baked"] is True
    assert cr["licence"] == "CC-BY-NC-4.0"
    assert cr["non_commercial"] is True
    assert cr["non_cc0"] is True
    assert len(cr["entries"]) == 1
    assert cr["entries"][0]["author"] == "Artist One"

    # Metadata helper exposes BAKED badge, title, recipe, bake version, licence, credits
    assert library_entry.is_baked(sc_data) is True
    meta = library_entry.baked_metadata(sc_data, paths.dir)
    assert meta["badge"] == "BAKED"
    assert meta["title"] == "Sacred Temple"
    assert meta["bake_version"] == recipe.BAKE_VERSION
    assert meta["recipe_key"] == r.recipe_key()
    assert meta["source_recipe"]["kind"] == "model"
    assert meta["source_live_id"] == "model:sacred_temple"
    assert meta["non_commercial"] is True

    # Stage Library indexes it and finds it by live title or "baked" tag
    with stage_lib.Library(tmp_path) as lib:
        res = lib.rescan()
        assert res.added == 1 and res.errors == [] and res.warnings == []
        by_title = lib.search(text="Sacred Temple")
        assert [c.slug for c in by_title] == [slug]
        by_tag = lib.search(tags=["baked"])
        assert [c.slug for c in by_tag] == [slug]
        rec = lib.get(sc_data["id"])
        assert rec is not None and rec.source == library_entry.PROGRAM
        assert rec.thumbnail == paths.thumbnail

    # Restart-safe lookup finds it by recipe_key
    assert library_entry.find_existing_by_key(tmp_path, r.recipe_key()) == slug
    assert library_entry.find_existing_by_key(tmp_path, "0" * 64) is None


def test_baked_clip_is_schedulable_by_full_show_pilot(tmp_path):
    r = recipe.chapter_recipe(
        "Cosmic Drift",
        [{"clips": ["gen:starfield"], "beats": 8}],
        theme="cosmic",
        tags=["calm", "ambient"],
        licence="CC0-1.0",
    )
    slug = lk_lib.unique_slug(tmp_path, r.slug_base())
    paths = lk_lib.clip_paths(tmp_path, slug, ".mov")
    paths.video.write_bytes(b"fake hap bytes")
    sc_data, _ = library_entry.write_baked_sidecars(
        paths, r, size=(852, 480), codec="hap", frames=120, thumb_frame=_dummy_frame(rgb=(30, 50, 120))
    )

    with stage_lib.Library(tmp_path) as lib:
        lib.rescan()
        rec = lib.get(sc_data["id"])
        assert rec is not None

    # Feed this baked clip into ShowPilot's library pool on a sparse deck
    pilot = showpilot.ShowPilot(seed=1)
    pilot.configure({"on": True, "style": "calm", "scene_bars": 4})
    state = {
        "deck": 0,
        "columns": 4,
        "layers": [{"index": 0, "uid": "l0", "opacity": 1.0, "opacity_max": 1.0, "hidden": False}],
        "cells": [],
        "playing": {},
        "cued": {},
        "library": [{"id": rec.id, "name": rec.slug, "tags": list(rec.tags), "palette": list(rec.palette)}],
    }
    emitted = []
    for beat in range(1, 36):
        cmds = pilot.tick(float(beat), 4.0, {"level": 0.25, "kick_n": 0.0, "voice_on": 0.0, "room_on": 0.0}, state)
        emitted.extend(cmds)
    placed = [c for c in emitted if c.get("cmd") == "slot_from_library"]
    assert any(c.get("clip_id") == rec.id for c in placed)


def test_explicit_live_thumbnail_is_reused_when_provided(tmp_path):
    live_thumb = tmp_path / "live_thumb.png"
    Image.new("RGB", (400, 225), (10, 200, 90)).save(live_thumb)
    r = recipe.model_recipe("orb", title="Orb")
    slug = lk_lib.unique_slug(tmp_path, r.slug_base())
    paths = lk_lib.clip_paths(tmp_path, slug, ".mov")
    paths.video.write_bytes(b"bytes")
    library_entry.write_baked_sidecars(
        paths, r, size=(852, 480), codec="hap", frames=120, thumb_frame=_dummy_frame(rgb=(250, 0, 0)),
        thumb_source=live_thumb,
    )
    img = Image.open(paths.thumbnail)
    px = np.asarray(img)
    # Green channel dominates (copied from live_thumb, not the red dummy frame)
    assert px[..., 1].mean() > px[..., 0].mean() + 80


def test_baked_metadata_ignores_traversing_credits_sidecar(tmp_path):
    secret = tmp_path / "secret.json"
    secret.write_text(json.dumps({"entries": [{"author": "SECRET"}]}), encoding="utf-8")
    clip_dir = tmp_path / "clips" / "c1"
    clip_dir.mkdir(parents=True)
    sc = {
        "provenance": {
            "program": library_entry.PROGRAM,
            "extra": {"baked": True, "credits_sidecar": "../../secret.json", "credits": []},
        }
    }
    meta = library_entry.baked_metadata(sc, clip_dir)
    assert meta is not None
    assert meta["credits"] == []
