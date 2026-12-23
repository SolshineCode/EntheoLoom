"""stage.reactivity: the multi-band reactor (rx.* signals), section awareness, the flash ceiling and the preset."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import reactivity as rx  # noqa: E402
from stage import drivers  # noqa: E402

BPM, FPS = 120.0, 60.0


class Feed:
    """Drives a Reactor frame by frame with synthetic analyser features."""

    def __init__(self, level=2.0, bpm=BPM):
        self.r = rx.Reactor(level)
        self.t = 0.0
        self.bpm = bpm
        self.n = dict(kick_n=0, snare_n=0, hat_n=0, onset_n=0)
        self.log = []

    def frame(self, kick=False, snare=False, hat=False, low=0.3, mid=0.3, high=0.3, level=0.5, bands=None):
        for k, on in (("kick_n", kick), ("snare_n", snare), ("hat_n", hat)):
            self.n[k] += bool(on)
        self.n["onset_n"] += bool(kick or snare or hat)
        beat = self.t * self.bpm / 60.0
        sig = dict(self.n, low=low, mid=mid, high=high, level=level, beat=beat, bpm=self.bpm, beats_per_bar=4.0,
                   **{f"band{i}": (bands[i] if bands else 0.2) for i in range(8)})
        out = self.r.step(sig, 1.0 / FPS, safe=getattr(self, "_safe", False))
        self.log.append(out)
        self.t += 1.0 / FPS
        return out

    def frame_safe(self, safe, **kw):
        self._safe = safe
        try:
            return self.frame(**kw)
        finally:
            self._safe = False

    def run(self, seconds, **kw):
        end = self.t + seconds
        while self.t < end - 1e-9:
            self.frame(**kw)


def test_reactivity_parse_and_clamp():
    assert rx.parse_level(None) == 1.0
    assert rx.parse_level(0) == 0.0 and rx.parse_level(2) == 2.0 and rx.parse_level("1.5") == 1.5
    for bad in (-0.1, 2.5, "x", True, float("nan")):
        with pytest.raises(ValueError):
            rx.parse_level(bad)


def test_signals_are_declared_drivers_sources_and_stay_in_range():
    f = Feed()
    f.run(3.0, kick=False)
    for name in f.log[-1]:
        assert name in rx.SIGNALS and name in drivers.AUDIO_SOURCES
    for o in f.log:
        assert all(0.0 <= v <= 1.0 for v in o.values())


def test_kick_has_fast_attack_and_decays_in_beats():
    f = Feed()
    f.run(1.0)
    hit = f.frame(kick=True)
    assert hit["rx.kick"] > 0.5                       # fast attack: on the frame that counted it
    half_beat = int(0.5 * FPS)                        # a beat is 0.5 s at 120 BPM
    for _ in range(half_beat):
        o = f.frame()
    assert o["rx.kick"] < 0.5 * hit["rx.kick"]        # musical decay: well down within a beat
    assert o["rx.snare"] == 0.0 and o["rx.hat"] == 0.0


def test_bands_do_not_cross_talk():
    f = Feed()
    f.run(1.0)
    k = [f.frame(kick=(i % 30 == 0), low=0.9 if i % 30 < 10 else 0.2)["rx.kick"] for i in range(120)]
    peaks_h = max(o["rx.hat"] for o in f.log[-120:])
    peaks_s = max(o["rx.snare"] for o in f.log[-120:])
    assert max(k) > 0.5 and peaks_h == 0.0 and peaks_s == 0.0
    g = Feed()
    g.run(1.0)
    for i in range(120):
        g.frame(hat=(i % 8 == 0), high=0.9 if i % 8 < 3 else 0.2)
    assert max(o["rx.hat"] for o in g.log[-120:]) > 0.5
    assert max(o["rx.kick"] for o in g.log[-120:]) == 0.0
    assert max(o["rx.snare"] for o in g.log[-120:]) == 0.0


def test_level_zero_silences_every_signal_but_keeps_them_in_range():
    f = Feed(level=0.0)
    f.run(0.5)
    for i in range(240):
        o = f.frame(kick=(i % 30 == 0), snare=(i % 60 == 15), hat=(i % 8 == 0))
        assert all(v == 0.0 for k, v in o.items() if k != "rx.roll") and o["rx.roll"] == 0.5   # the roll rests at centre


def test_level_scales_the_response():
    a, b = Feed(level=0.5), Feed(level=2.0)
    for f in (a, b):
        f.run(1.0)
    ha, hb = a.frame(kick=True)["rx.kick"], b.frame(kick=True)["rx.kick"]
    assert 0.0 < ha < hb


def test_beat_pulse_is_locked_to_the_beat_even_without_any_onsets():
    f = Feed()
    f.run(0.0)
    beat_frames = int(FPS * 60 / BPM)                   # 30 frames
    vals = [f.frame()["rx.beat"] for _ in range(beat_frames * 4)]
    for i in range(0, len(vals), beat_frames):
        assert vals[i] > 0.9 and vals[i + beat_frames - 1] < 0.1
    # and a whole bar of the roll: one sine cycle
    roll = [o["rx.roll"] for o in f.log[:beat_frames * 4]]
    assert max(roll) - min(roll) > 0.5


def test_downbeat_accent_is_bigger_on_the_phrase_start_than_on_other_bars():
    f = Feed()
    bar = int(FPS * 4 * 60 / BPM)                       # 120 frames
    f.run(0.0)
    accents = []
    for i in range(bar * 5 + 3):
        o = f.frame()
        if i % bar == 1:
            accents.append(o["rx.accent"])
    assert accents[1] > 0.2                              # an ordinary bar line is accented
    assert accents[4] > accents[1]                       # bar 4 starts a new phrase: larger


def _loud_quiet(f, bars, level_, low_, density):
    for _ in range(bars):
        for beat in range(4):
            for fr in range(30):
                on = fr == 0 and (density >= 1)
                f.frame(kick=on, snare=(fr == 0 and beat in (1, 3) and density >= 2), hat=(fr in (0, 15) and density >= 2),
                        level=level_, low=low_)


def test_section_awareness_breakdown_is_restrained_and_the_drop_is_bigger():
    f = Feed()
    _loud_quiet(f, 8, 0.7, 0.6, 2)                      # steady groove
    steady = f.log[-1]["rx.gain"]
    _loud_quiet(f, 6, 0.2, 0.1, 0)                      # breakdown: quiet, no drums
    breakdown = f.log[-1]["rx.gain"]
    assert f.r.section == "breakdown"
    _loud_quiet(f, 1, 0.95, 0.9, 2)                     # the drop lands
    _loud_quiet(f, 1, 0.95, 0.9, 2)
    drop = max(o["rx.gain"] for o in f.log[-240:])
    assert breakdown < steady * 0.8 < steady < drop
    assert f.r.section == "drop"


def test_a_build_ramps_the_gain_up():
    f = Feed()
    _loud_quiet(f, 6, 0.3, 0.2, 1)
    start = f.log[-1]["rx.gain"]
    for i in range(8):                                  # a bar-by-bar rise
        _loud_quiet(f, 1, 0.3 + 0.06 * i, 0.2 + 0.05 * i, 1 + (i > 3))
    assert f.r.section in ("build", "drop")
    assert f.log[-1]["rx.gain"] > start


def _flash_run(safe):
    f = Feed(level=2.0)
    f.run(0.5)
    rises, prev, peak = 0, 0.0, 0.0
    for i in range(600):                                # 10 s of kicks on every 4th frame (15 Hz)
        f.t += 0.0
        sig = dict(f.n)
        o = f.frame_safe(safe, kick=(i % 4 == 0), snare=(i % 4 == 2), low=1.0, level=1.0)
        rises += o["rx.flash"] > prev + 0.2
        prev, peak = o["rx.flash"], max(peak, o["rx.flash"])
    return rises, peak


def test_flash_is_uncapped_by_default_and_capped_only_with_the_opt_in_limiter():
    rises, peak = _flash_run(False)
    assert peak > 0.95 and rises > 35                   # not held to 3 Hz or to a ceiling: flash safety is opt-in
    rises, peak = _flash_run(True)
    assert peak <= rx.SAFE_FLASH_CEILING + 1e-9 and rises <= 3 * 10 + 1
    assert rx.FLASH_MAX_DELTA <= 0.3 and rx.FLASH_MAX_HZ <= 3.0
    assert rx.SAFE_FLASH_CEILING * 2.0 * rx.BRIGHT_AMOUNT <= rx.FLASH_MAX_DELTA + 1e-9


def test_preset_is_valid_commands_and_never_touches_the_flash_limiter():
    cmds = rx.preset()
    assert cmds and all(isinstance(c, dict) and "cmd" in c for c in cmds)
    assert not any("flash" in str(c.get("cmd", "")) or "limit" in str(c.get("path", "")) for c in cmds)
    for c in cmds:
        if c["cmd"] == "driver_add":
            drivers.validate(c["spec"])                  # every driver is a legal spec reading a declared source
            assert c["spec"]["kind"] != "audio" or c["spec"]["source"] in drivers.AUDIO_SOURCES
    fx = [c["type"] for c in cmds if c["cmd"] == "fx_add"]
    assert "camera" in fx and "rgb_split" in fx and "displace" in fx
    assert rx.preset("off") == []
    with pytest.raises(ValueError):
        rx.preset("nope")


def test_each_band_drives_its_own_parameters_in_the_preset():
    """kick -> camera/displace, snare -> rgb_split/radial blur, hat -> edges/glow, mid/centroid -> colour: and no
    parameter is driven by two unrelated bands."""
    cmds = rx.preset()
    fx = [c["type"] for c in cmds if c["cmd"] == "fx_add"]
    by_src = {}
    for c in cmds:
        if c["cmd"] == "driver_add":
            idx = int(c["path"].split("/")[2])
            by_src.setdefault(c["spec"].get("source"), set()).add(fx[idx])
    assert {"camera", "displace"} <= by_src["rx.kick"] | by_src["rx.bass"]
    assert {"rgb_split", "blur_radial"} <= by_src["rx.snare"]
    assert "edges" in by_src["rx.hat"]
    assert "color" in by_src["rx.centroid"] | by_src["rx.mid"]
    assert "rgb_split" not in by_src["rx.hat"] and "edges" not in by_src["rx.kick"]
