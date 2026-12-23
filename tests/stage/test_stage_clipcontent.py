import json

import numpy as np
import pytest

from stage import clipcontent as cc

PIL = pytest.importorskip("PIL.Image")


def _clip(tmp_path, name, rgb):
    d = tmp_path / name
    d.mkdir()
    PIL.fromarray(rgb.astype(np.uint8)).save(d / f"{name}.jpg")
    return d


def _colour(h=90, w=160):
    rng = np.random.default_rng(1)
    a = np.zeros((h, w, 3))
    a[..., 0] = 200 * rng.random((h, w))
    a[..., 2] = 220
    a[..., 1] = 40
    return a


def test_colourful_clip_is_left_alone(tmp_path):
    r = cc.restraint(_clip(tmp_path, "col", _colour()))
    assert r["chroma"] == 1.0 and r["roll"] == 1.0 and r["why"] == ""


def test_monochrome_clip_holds_back_the_chromatic_reactions(tmp_path):
    g = _colour().mean(axis=2, keepdims=True).repeat(3, axis=2)
    r = cc.restraint(_clip(tmp_path, "mono", g))
    assert r["chroma"] == cc.CHROMA_MONO and "monochrome" in r["why"] and r["roll"] == 1.0


def test_letterboxed_clip_flattens_the_roll(tmp_path):
    a = _colour(90, 160)
    a[:12] = 0
    a[-12:] = 0
    r = cc.restraint(_clip(tmp_path, "box", a))
    assert r["roll"] == 0.0 and r["chroma"] == cc.CHROMA_LETTERBOX and "letterbox" in r["why"]


def test_no_thumbnail_means_no_restraint(tmp_path):
    d = tmp_path / "none"
    d.mkdir()
    assert cc.restraint(d) == dict(chroma=1.0, roll=1.0, why="")
    (d / "none.loop.json").write_text(json.dumps(dict(thumbnail="../x.jpg")))
    assert cc.restraint(d)["chroma"] == 1.0
