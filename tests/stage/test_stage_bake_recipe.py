"""TDD tests for stage.bake.recipe: recipes, presets, variant expansion, and compositor plan generation."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage.bake import recipe  # noqa: E402


def test_venue11_preset_and_codec_alignment():
    p = recipe.PRESETS["venue11"]
    assert p["size"] == (854, 480)
    assert p["fps"] == 30
    # HAP needs multiples of 4; h264_intra needs even dimensions
    assert recipe.align_size((854, 480), "hap") == (852, 480)
    assert recipe.align_size((854, 480), "hap_q") == (852, 480)
    assert recipe.align_size((854, 480), "hap_alpha") == (852, 480)
    assert recipe.align_size((854, 480), "h264_intra") == (854, 480)
    # Codec auto-selection prefers HAP, falls back to h264_intra
    assert recipe.choose_codec("auto", has_hap=True, alpha=False) == "hap"
    assert recipe.choose_codec("auto", has_hap=True, alpha=True) == "hap_alpha"
    assert recipe.choose_codec("auto", has_hap=False, alpha=False) == "h264_intra"
    assert recipe.choose_codec("auto", has_hap=False, alpha=True) == "h264_intra"
    with pytest.raises(ValueError, match="codec"):
        recipe.choose_codec("prores", has_hap=True)


def test_model_recipe_roundtrip_and_stable_key():
    r1 = recipe.model_recipe(
        "temple",
        skin="clip-neon-1",
        camera_move="hero_tilt",
        look={"glow": 0.4, "edges": 0.8},
        tags=["sacred", "gold"],
        licence="CC-BY-4.0",
        credits=[{"asset": "model:temple", "author": "Artist A", "licence": "CC-BY-4.0"}],
    )
    assert r1.kind == "model"
    assert r1.title == "temple"
    assert r1.source_live_id == "model:temple"
    assert r1.size == (854, 480)
    assert r1.fps == 30
    assert "baked" in r1.tags and "model" in r1.tags and "sacred" in r1.tags
    assert r1.required_models() == ["temple"]
    assert r1.required_clips() == ["clip-neon-1"]

    d = r1.to_dict()
    r2 = recipe.BakeRecipe.from_dict(d)
    assert r2 == r1
    assert r2.recipe_key() == r1.recipe_key()

    # Changing a pixel-affecting field changes the recipe key; changing title/credits alone does not
    r3 = recipe.model_recipe("temple", skin="clip-neon-1", camera_move="orbit")
    assert r3.recipe_key() != r1.recipe_key()
    r4 = recipe.model_recipe(
        "temple",
        skin="clip-neon-1",
        camera_move="hero_tilt",
        look={"glow": 0.4, "edges": 0.8},
        title="Custom Name",
    )
    assert r4.recipe_key() == r1.recipe_key()


def test_expand_model_variants_across_moves_and_skins():
    variants = recipe.expand_model_variants(
        "lotus",
        camera_moves=("orbit", "hero_tilt", "low_sweep"),
        skins=(None, "skin-fire", "skin-water"),
        tags=["neon"],
    )
    assert len(variants) == 9
    keys = {v.recipe_key() for v in variants}
    assert len(keys) == 9
    assert all(v.kind == "model" and v.params["model"] == "lotus" for v in variants)
    assert any(v.params["skin"] is None for v in variants)
    assert any(v.params["skin"] == "skin-fire" for v in variants)


def test_fly_recipe_and_variants_build_periodic_plans():
    variants = recipe.expand_fly_variants(
        "city_street",
        axis=0,
        fly_moves=("cruise", "banked", "weave"),
        skins=(None, "skin-cyber"),
    )
    assert len(variants) == 6
    r = variants[1]  # banked
    assert r.kind == "fly"
    assert r.source_live_id == "model:city_street"
    plans = recipe.build_plans(r, clip_meta={"skin-cyber": {"frames": 60, "beats": 4}})
    expected_frames = recipe.frame_count(r.beats, r.bpm, r.fps)
    assert len(plans) == expected_frames
    # Every plan has the exact compositor shape: beat, bpm, dt, master, layers, preview
    p0 = plans[0]
    assert p0["master"] == 1.0 and p0["preview"] == []
    draw0 = p0["layers"][0]["draws"][0]
    assert draw0["clip_id"] == "model:city_street"
    assert draw0["gen"]["fly"] == 1.0
    assert draw0["gen"]["axis"] == 0.0
    # Periodic boundary: phase at u=0 matches phase at u=1
    p_end = recipe.build_plan_at(r, expected_frames, expected_frames)
    assert p_end["layers"][0]["draws"][0]["gen"]["roll"] == pytest.approx(draw0["gen"]["roll"], abs=1e-6)
    assert p_end["layers"][0]["draws"][0]["gen"]["lane_x"] == pytest.approx(draw0["gen"]["lane_x"], abs=1e-6)


def test_morph_pairs_and_roundtrip_plan_symmetry():
    pairs = recipe.expand_morph_pairs([("clip-a", "clip-b"), ("model:cube", "model:sphere")], mode="roundtrip")
    assert len(pairs) == 2
    r = pairs[0]
    assert r.kind == "morph"
    assert r.required_clips() == ["clip-a", "clip-b"]
    assert pairs[1].required_models() == ["cube", "sphere"]

    plans = recipe.build_plans(r, clip_meta={"clip-a": {"frames": 120}, "clip-b": {"frames": 120}})
    assert len(plans) == 120
    # Start and end both show A at morph progress ~0; midpoint shows B at morph progress ~1
    mid = plans[len(plans) // 2]["layers"][0]["draws"]
    start = plans[0]["layers"][0]["draws"]
    end = recipe.build_plan_at(r, len(plans), len(plans))["layers"][0]["draws"]
    assert start[1]["reveal"]["kind"] == "morph"
    assert start[1]["reveal"]["progress"] == pytest.approx(0.0, abs=1e-4)
    assert end[1]["reveal"]["progress"] == pytest.approx(0.0, abs=1e-4)
    assert mid[1]["reveal"]["progress"] == pytest.approx(1.0, abs=1e-3)


def test_themed_show_chapters_from_theme_and_stage_show():
    theme_doc = {
        "theme": "cosmic-temple",
        "licence": "CC-BY-4.0",
        "credits": [{"asset": "theme:cosmic-temple", "author": "Studio", "licence": "CC-BY-4.0"}],
        "chapters": [
            {
                "name": "Arrival",
                "beats": 8,
                "tags": ["calm", "ambient"],
                "scenes": [
                    {"clips": ["clip-nebula"], "beats": 4, "transition": "fade"},
                    {"clips": ["model:temple"], "beats": 4, "transition": "morph"},
                ],
            },
            {
                "name": "Ascent",
                "beats": 8,
                "tags": ["neon", "energy"],
                "scenes": [
                    {"clips": ["clip-tunnel", "model:lotus"], "beats": 8, "transition": "iris"},
                ],
            },
        ],
    }
    chapters = recipe.chapters_from_show(theme_doc)
    assert len(chapters) == 2
    assert chapters[0].kind == "chapter"
    assert chapters[0].title == "Arrival"
    assert "cosmic-temple" in chapters[0].tags and "baked" in chapters[0].tags
    assert chapters[0].required_clips() == ["clip-nebula"]
    assert chapters[0].required_models() == ["temple"]

    plans = recipe.build_plans(chapters[0])
    assert len(plans) == 120
    # Frame 5 is inside the wrap-around transition from scene 1 back into scene 0
    assert [d["clip_id"] for d in plans[5]["layers"][0]["draws"]] == ["model:temple", "clip-nebula"]
    # Mid scene 0 (beat 2) shows clip-nebula; mid scene 1 (beat 6) shows model:temple
    assert [d["clip_id"] for d in plans[30]["layers"][0]["draws"]] == ["clip-nebula"]
    assert [d["clip_id"] for d in plans[90]["layers"][0]["draws"]] == ["model:temple"]


def test_chapters_from_stage_composition_show_json():
    stage_show = {
        "format": "stage-comp",
        "version": 1,
        "layers": [
            {"uid": "l0", "name": "Base", "blend": "add", "bank": {"opacity": {"base": 1.0}}},
            {"uid": "l1", "name": "Top", "blend": "alpha", "bank": {"opacity": {"base": 0.8}}},
        ],
        "decks": [
            {
                "name": "Act One",
                "columns": 2,
                "slots": {
                    "0:0": {"clip": {"id": "clip-1", "name": "Clip 1", "beats": 4, "frames": 60, "fps": 30}},
                    "1:0": {"clip": {"id": "model:orb", "name": "3D: orb", "beats": 4, "frames": 1, "fps": 60}},
                    "0:1": {"clip": {"id": "clip-2", "name": "Clip 2", "beats": 4, "frames": 60, "fps": 30}},
                },
            }
        ],
    }
    chapters = recipe.chapters_from_show(stage_show, show_name="my-set")
    assert len(chapters) == 1
    assert chapters[0].title == "Act One"
    assert set(chapters[0].required_clips()) == {"clip-1", "clip-2"}
    assert chapters[0].required_models() == ["orb"]
    plans = recipe.build_plans(chapters[0])
    assert len(plans) == recipe.frame_count(chapters[0].beats, chapters[0].bpm, chapters[0].fps)


def test_invalid_recipes_raise_clear_value_errors():
    with pytest.raises(ValueError, match="camera_move"):
        recipe.model_recipe("temple", camera_move="teleport")
    with pytest.raises(ValueError, match="axis"):
        recipe.fly_recipe("city_street", axis=9)
    with pytest.raises(ValueError, match="mode"):
        recipe.morph_recipe("a", "b", mode="explode")
    with pytest.raises(ValueError, match="scene"):
        recipe.chapter_recipe("Empty", [])


def test_bake_recipe_from_dict_validates_params_size_and_bools():
    with pytest.raises(ValueError, match="model"):
        recipe.BakeRecipe.from_dict({"kind": "model", "title": "x", "params": {"model": "../../evil"}})
    with pytest.raises(ValueError, match="size"):
        recipe.BakeRecipe.from_dict({"kind": "model", "title": "x", "size": [-10, 480], "params": {"model": "temple"}})
    with pytest.raises(ValueError, match="fps"):
        recipe.BakeRecipe.from_dict({"kind": "model", "title": "x", "fps": True, "params": {"model": "temple"}})
    with pytest.raises(ValueError, match="source_a"):
        recipe.BakeRecipe.from_dict({"kind": "morph", "title": "x", "params": {}})
    with pytest.raises(ValueError, match="scene"):
        recipe.BakeRecipe.from_dict({"kind": "chapter", "title": "x", "params": {}})
