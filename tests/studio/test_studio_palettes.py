"""studio.palettes: smooth cyclic gradients any look can use."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from studio import palettes as pl  # noqa: E402

REQUIRED = ("neon", "sunset", "deep_sea", "forest", "gold", "ultraviolet", "pastel")


def test_at_least_twelve_palettes_including_the_asked_for_ones():
    names = pl.names()
    assert len(names) >= 12
    for n in REQUIRED:
        assert n in names


@pytest.mark.parametrize("name", pl.names())
def test_every_palette_is_a_smooth_cycle(name):
    lut = pl.lut(name, 256)
    assert lut.shape == (256, 3) and lut.dtype == np.float32
    assert lut.min() >= 0.0 and lut.max() <= 1.0
    steps = np.abs(np.diff(np.vstack([lut, lut[:1]]), axis=0)).max(1)   # includes the wrap step 255 -> 0
    assert steps.max() < 0.08, f"{name} has a jump of {steps.max():.3f}"
    assert steps[-1] <= 2.5 * max(np.median(steps), 1e-4) + 0.01        # the wrap is no worse than any other step
    assert lut.max() > 0.6                                              # something bright to draw with


@pytest.mark.parametrize("name", pl.names())
def test_palette_stops_are_hex_and_at_most_eight(name):
    hexes = pl.hex_colours(name)
    assert 2 <= len(hexes) <= 8
    assert all(h.startswith("#") and len(h) == 7 for h in hexes)


def test_lut_passes_through_its_stops():
    stops = pl.PALETTES["neon"]
    lut = pl.lut("neon", 512)
    for k, c in enumerate(stops):
        i = int(round(k * 512 / len(stops))) % 512
        assert np.allclose(lut[i], np.asarray(c), atol=0.02)


def test_lut_texture_bytes_and_unknown_name():
    b = pl.lut_bytes("gold", 256)
    assert isinstance(b, bytes) and len(b) == 256 * 3
    with pytest.raises(KeyError):
        pl.lut("no-such-palette")


def test_gold_on_black_has_a_true_black_end():
    lut = pl.lut("gold", 256)
    assert lut.max(1).min() < 0.03
