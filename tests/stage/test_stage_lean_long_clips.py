"""Lean Mode and long clips: a long clip is judged on its streaming window, not its whole length."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from stage.lean import budgets as lb  # noqa: E402
from stage.lean import gate as lg  # noqa: E402
from stage.lean import profile as lp  # noqa: E402


def long_clip(w, h, fps=(30, 1), frames=18000, codec="hap"):
    return dict(id="film", slug="film", width=w, height=h, fps=list(fps), frames=frames, codec=codec, kind="long",
                tags=["long"])


def test_a_ten_minute_480p_long_clip_streams_live_on_venue11():
    g = lg.CapabilityGate(lp.get_preset("venue11"))
    e = g.classify_clip(long_clip(854, 480))
    assert e.cost == lg.LIVE_OK and "streams from disk" in e.reason
    same_as_loop = dict(long_clip(854, 480))
    same_as_loop.pop("kind")
    assert g.classify_clip(same_as_loop).cost == lg.BAKED_ONLY      # held whole it would never fit


def test_a_long_clip_whose_window_does_not_fit_is_baked_only_with_one_line_reason():
    g = lg.CapabilityGate(lp.get_preset("venue11"))
    e = g.classify_clip(long_clip(1280, 1280, fps=(60, 1), codec="hap_q"))
    assert e.cost == lg.BAKED_ONLY and "read-ahead" in e.reason and "\n" not in e.reason
    big = g.classify_clip(long_clip(1920, 1080))
    assert big.cost == lg.BAKED_ONLY and "live playback limit" in big.reason


def test_lean_off_plays_any_long_clip_and_defaults_are_unchanged():
    assert lg.CapabilityGate(lp.get_preset("off")).classify_clip(long_clip(3840, 2160)).cost == lg.LIVE_OK
    v11 = lp.get_preset("venue11")
    assert v11.vram_budget_mb == 224
    assert lb.stream_ring_mb(v11.vram_budget_mb) <= lb.max_clip_vram_mb(v11)
    assert lb.stream_ring_mb(1200) == lb.STREAM_MAX_MB
