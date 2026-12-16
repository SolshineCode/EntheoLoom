"""Volumetric smoke and fog morph (mode 10, kind fog3d) drawn by the compositor. Needs an OpenGL 3.3 context."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

moderngl = pytest.importorskip("moderngl")

from stage import anchors as an  # noqa: E402
from stage import morph  # noqa: E402
from test_stage_morph_gl import _flashes, ctx, env, lit, mdraw, ready, shot, tr  # noqa: E402,F401


def diff(a, b):
    return float(np.abs(a[..., :3] - b[..., :3]).mean())


@pytest.mark.parametrize("profile", ["lean", "full"])
def test_fog_ends_match_plain_models_and_middle_has_volumetric_wisps(env, profile):
    env["comp"]._models.morphs.fog_profile = profile
    ready(env, "slab", "pillar")
    slab = shot(env, mdraw("model:slab"))
    pillar = shot(env, mdraw("model:pillar"))
    assert np.array_equal(shot(env, mdraw("model:pillar", tr(0.0, mode=morph.FOG_MODE))), slab)
    assert np.array_equal(shot(env, mdraw("model:pillar", tr(1.0, mode=morph.FOG_MODE))), pillar)
    mid = shot(env, mdraw("model:pillar", tr(0.5, mode=morph.FOG_MODE), morph_fluid=0.75, morph_flow=0.7, morph_lines=0.7))
    assert lit(mid).sum() > 80
    assert diff(mid, slab) > 0.01 and diff(mid, pillar) > 0.01


@pytest.mark.parametrize("profile", ["lean", "full"])
def test_fog_transition_is_continuous_never_blank_and_within_flash_limits(env, profile):
    env["comp"]._models.morphs.fog_profile = profile
    ready(env, "slab", "pillar")
    frames = []
    prev = None
    for i in range(0, 121):
        img = shot(env, mdraw("model:pillar", tr(i / 120.0, mode=morph.FOG_MODE),
                              morph_fluid=0.75, morph_flow=0.7, morph_lines=0.7, morph_color=0.4),
                   beat=i / 30.0)
        assert lit(img).sum() > 40, i
        if prev is not None:
            assert diff(img, prev) < 0.04, (i, diff(img, prev))
        prev = img
        frames.append(img[..., :3])
    assert _flashes(frames, fps=30.0) < 0.25


def test_fog_uses_anchors_when_present(env):
    env["comp"]._models.morphs.fog_profile = "full"
    an.save(env["dir"], "slab", dict(eye_l=[-0.2, 0.2, 0.5], eye_r=[0.2, 0.2, 0.5], mouth=[0.0, -0.1, 0.5]))
    an.save(env["dir"], "pillar", dict(eye_l=[-0.2, 0.2, 0.5], eye_r=[0.2, 0.2, 0.5], mouth=[0.0, -0.1, 0.5]))
    ready(env, "slab", "pillar")
    img_on = shot(env, mdraw("model:pillar", tr(0.5, mode=morph.FOG_MODE), morph_anchor=1, morph_fluid=0.6))
    img_off = shot(env, mdraw("model:pillar", tr(0.5, mode=morph.FOG_MODE), morph_anchor=0, morph_fluid=0.6))
    assert lit(img_on).sum() > 40 and lit(img_off).sum() > 40
