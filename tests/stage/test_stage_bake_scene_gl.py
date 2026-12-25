"""The captured scenes on a real OpenGL context, small: loops that close, a transition from nothing to nothing, hands by themselves."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
moderngl = pytest.importorskip("moderngl")
pytest.importorskip("cv2")
from stage.bake import beatgrid as G, runner  # noqa: E402
from stage.bake.scene import Scene  # noqa: E402

SIZE = (192, 108)


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no OpenGL 3.3 context: {e}")
    yield c
    c.release()


def film(ctx, scene, fps=30, **kw):
    with ctx:                                                            # another test may have made, and let go, a context of its own
        return np.stack(list(scene.frames(SIZE, fps, over=2, ctx=ctx, **kw)))


@pytest.mark.parametrize("scene", [Scene("blocks", beats=4), Scene("blocks", room="corner", beats=4), Scene("hands", beats=8)])
def test_a_loop_runs_into_itself(ctx, scene):
    f = film(ctx, scene)[..., :3].astype(float)
    n = len(f)
    assert n == scene.count(30) and f.max() > 100
    step = np.array([np.abs(f[(i + 1) % n] - f[i]).mean() for i in range(n)])
    beat = n // scene.beats
    others = [step[k * beat - 1] for k in range(1, scene.beats)]
    assert step[-1] <= 1.35 * max(max(others), step[0], step[-2], np.percentile(step, 90)), "the seam is no larger a step than another beat, or than its neighbours: a cast swings right through it"


def test_the_two_rooms_are_filled_and_the_corner_has_three_walls(ctx):
    for room in ("front", "corner"):
        f = film(ctx, Scene("blocks", room=room, beats=4), every=30)
        assert (f[..., :3].max(-1) > 6).mean() > 0.80 and (f[..., 3] == 255).all()


def test_the_transition_comes_from_nothing_covers_everything_and_goes(ctx):
    f = film(ctx, Scene("wipe", beats=4))
    a = f[..., 3].astype(float) / 255
    assert a[0].max() == 0.0 and a[-1].mean() < 0.01
    whole = a.reshape(len(a), -1).min(1) > 0.99
    assert whole.any(), "for a moment the scene behind it is hidden altogether: then it changes"
    i = np.nonzero(whole)[0]
    assert 0.25 < i[0] / len(a) < 0.45 and 0.44 < i[-1] / len(a) < 0.56


def test_hands_alone_are_whole_and_only_hands(ctx):
    f = film(ctx, Scene("hands", beats=8, layer="hands"), every=8)
    a = f[..., 3] > 127
    assert (a.reshape(len(a), -1).mean(1) > 0.02).all() and a.mean() < 0.35
    edge = np.concatenate([a[:, 0].ravel(), a[:, :, 0].ravel(), a[:, :, -1].ravel()])
    assert edge.mean() < 0.002, "the arms come from below; nowhere else are they cut off by the picture's edge"


def test_the_layers_of_a_set_lie_on_each_other(ctx):
    base, light = (film(ctx, Scene("blocks", room="corner", beats=4, layer=k), every=20)[..., :3].astype(int) for k in ("base", "accent"))
    both = np.clip(base + light, 0, 255)
    assert light.min() >= 0 and both.mean() > 1.1 * base.mean()
    assert np.corrcoef(base.ravel(), both.ravel())[0, 1] > 0.9, "the same blocks in more light"


def test_a_scene_becomes_a_clip_with_what_belongs_to_it(ctx, tmp_path):
    from loopkit import library
    from stage.bake import harvest as H
    from loopkit.encode import find_ffmpeg
    if not find_ffmpeg().hap:
        pytest.skip("no ffmpeg with a hap encoder")
    part, rec = H.recipes("blocks-corner", "small", beats=4)[0]
    from dataclasses import replace
    rec = replace(rec, size=SIZE)
    r = runner.bake_one(rec, tmp_path)
    d = next(c.data for c in library.scan(tmp_path).clips if c.slug == r.slug)
    assert d["beats"] == 4 and d["frames"] == 60 and {"baked", "blocks", "depth", "3d", "lean"} <= set(d["tags"])
    assert (tmp_path / "clips" / r.slug / f"{r.slug}.jpg").is_file() and (tmp_path / "clips" / r.slug / f"{r.slug}.credits.json").is_file()


def test_the_rise_and_the_beat_need_no_graphics():
    assert G.rise(8, 16) == 1.0 and G.rise(0, 16) == 0.0


@pytest.mark.parametrize("scene", [Scene("blocks", room="corner", beats=4), Scene("wipe", beats=4), Scene("hands", beats=4)])
def test_a_scene_drawn_in_two_pieces_is_the_same(ctx, scene):
    whole = film(ctx, scene)
    second = film(ctx, scene, start=40)
    assert len(second) == len(whole) - 40 and np.abs(whole[40:].astype(int) - second.astype(int)).max() <= 1


def test_a_mudra_comes_out_of_nothing_is_held_and_leaves_nothing(ctx):
    s = Scene("mudra", gesture="dhyana", beats=32, layer="hands")
    f = film(ctx, s)
    a = f[..., 3].reshape(len(f), -1).mean(1)
    assert a[0] == 0.0 and a[-5:].max() == 0.0 and np.abs(np.diff(a)).max() < 12.0, "it neither pops up nor vanishes at once"
    held = a[100:-110]
    assert held.min() > 25 and held.max() - held.min() < 0.25 * held.max(), "whole for all of the middle"
    assert np.abs(film(ctx, s, start=300).astype(int) - f[300:].astype(int)).max() <= 1
    g = film(ctx, Scene("mudra", gesture="dhyana", beats=32), every=120)
    assert (g[..., 3] == 255).all() and g[0].max() > 20, "before a set, the set is there when the hands are not"


def test_a_mudra_is_no_short_decoration():
    with pytest.raises(ValueError, match="16 seconds"):
        Scene("mudra", gesture="dhyana", beats=8)
    with pytest.raises(ValueError, match="one of gyan"):
        Scene("mudra", gesture="wave", beats=32)


@pytest.mark.parametrize("way", ["front", "ring"])
def test_turning_blocks_change_every_point_once_in_and_once_out(ctx, way):
    from test_stage_bake_turning import turns
    s = Scene("turn", beats=16, calm=True, way=way)
    f = film(ctx, s)
    a = f[..., 3:] / 255.0
    for behind in (0, 255):
        assert turns((((f[..., :3] * a + behind * (1 - a)) / 255.0) ** 2.2).mean(-1)).max() <= 2
    assert a[0].max() == 0 and a[-1].max() == 0 and (a[len(f) // 2] == 1).all()
    assert np.abs(film(ctx, s, start=100).astype(int) - f[100:].astype(int)).max() == 0
