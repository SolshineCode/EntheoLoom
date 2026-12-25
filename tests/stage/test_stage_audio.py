"""Tests for stage.audio. Pure numpy with synthetic signals; no audio device is ever opened."""
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from stage.audio import Analyzer, LoopbackSource, list_devices  # noqa: E402

SR = 48000
KEYS = (["level", "low", "mid", "high"] + [f"band{i}" for i in range(8)]
        + ["kick", "snare", "hat", "onset", "flux", "silence"])


def t_axis(dur):
    return np.arange(int(dur * SR)) / SR


def tone(freq, dur, amp=0.5):
    return (amp * np.sin(2 * np.pi * freq * t_axis(dur))).astype(np.float32)


def feed_chunks(an, x, chunk=512):
    for i in range(0, len(x), chunk):
        an.feed(x[i:i + chunk])


def check_valid(f):
    for k in KEYS:
        assert k in f, k
        v = f[k]
        assert isinstance(v, float), (k, type(v))
        assert np.isfinite(v) and 0.0 <= v <= 1.0, (k, v)


def kick_burst(dur=0.12):
    t = t_axis(dur)
    env = np.minimum(t / 0.004, 1.0) * np.exp(-t / 0.035)
    return (0.8 * env * np.sin(2 * np.pi * 60 * t)).astype(np.float32)


def hat_burst(dur=0.03):
    t = t_axis(dur)
    env = np.sin(np.pi * t / dur) ** 2
    return (0.5 * env * np.sin(2 * np.pi * 8000 * t)).astype(np.float32)


def place(total, bursts_at, burst):
    x = np.zeros(int(total * SR), dtype=np.float32)
    for tt in bursts_at:
        i = int(round(tt * SR))
        n = min(len(burst), len(x) - i)
        x[i:i + n] += burst[:n]
    return x


def detect_times(an, x, name, chunk=512):
    times, last = [], an.onset_count(name)
    for i in range(0, len(x), chunk):
        an.feed(x[i:i + chunk])
        c = an.onset_count(name)
        if c > last:
            times += [(i + min(chunk, len(x) - i)) / SR] * (c - last)
            last = c
    return times


# ---- bands -----------------------------------------------------------------

def test_all_keys_present_at_start():
    f = Analyzer().features()
    check_valid(f)
    assert f["silence"] == 0.0


def test_low_tone_lights_low_only():
    an = Analyzer()
    feed_chunks(an, tone(60, 1.0))
    f = an.features()
    assert f["low"] > 0.6
    assert f["mid"] < 0.15 and f["high"] < 0.15
    assert f["low"] > 4 * max(f["mid"], f["high"])


def test_high_tone_lights_high_only():
    an = Analyzer()
    feed_chunks(an, tone(6000, 1.0))
    f = an.features()
    assert f["high"] > 0.6
    assert f["low"] < 0.15 and f["mid"] < 0.15


def test_mid_tone_lights_mid_only():
    an = Analyzer()
    feed_chunks(an, tone(800, 1.0))
    f = an.features()
    assert f["mid"] > 0.6 and f["low"] < 0.15 and f["high"] < 0.15


def test_log_bands_ordered_by_frequency():
    an = Analyzer()
    feed_chunks(an, tone(1000, 1.0))
    f = an.features()
    best = max(range(8), key=lambda i: f[f"band{i}"])
    assert best in (3, 4)
    an2 = Analyzer()
    feed_chunks(an2, tone(10000, 1.0))
    f2 = an2.features()
    assert max(range(8), key=lambda i: f2[f"band{i}"]) in (6, 7)


@pytest.mark.parametrize("name", ["zeros", "dc", "noise", "nan_inf", "huge", "empty"])
def test_values_in_range_for_awkward_input(name):
    rng = np.random.default_rng(1)
    an = Analyzer()
    if name == "zeros":
        x = np.zeros(SR)
    elif name == "dc":
        x = np.full(SR, 0.7)
    elif name == "noise":
        x = rng.uniform(-1, 1, SR)
    elif name == "nan_inf":
        x = rng.uniform(-1, 1, SR)
        x[::97] = np.nan
        x[5::131] = np.inf
        x[9::151] = -np.inf
    elif name == "huge":
        x = rng.standard_normal(SR) * 20000.0
    else:
        x = np.zeros(0)
    an.feed(x.astype(np.float32 if name != "huge" else np.float64))
    an.feed(np.zeros(0))
    an.feed(np.zeros((0, 2)))
    check_valid(an.features())
    s = an.spectrum()
    assert np.all(np.isfinite(s)) and s.min() >= 0.0 and s.max() <= 1.0


def test_stereo_equals_mono_when_channels_match():
    x = tone(500, 0.5)
    a, b = Analyzer(now=lambda: 0.0), Analyzer(now=lambda: 0.0)       # fixed clock: pulses must not decay between feeds
    a.feed(x)
    b.feed(np.stack([x, x], axis=1))
    fa, fb = a.features(), b.features()
    for k in KEYS:
        assert fa[k] == pytest.approx(fb[k], abs=1e-5), k


def test_spectrum_small_and_peaks_at_tone():
    an = Analyzer()
    feed_chunks(an, tone(1000, 0.5))
    s = an.spectrum()
    assert isinstance(s, np.ndarray) and 8 <= len(s) <= 256
    assert s.max() > 0.5
    assert 0.2 < np.argmax(s) / len(s) < 0.8   # 1 kHz sits mid-way on a log axis from 40 Hz to 16 kHz


def test_release_argument_controls_decay():
    out = {}
    for rel in (0.05, 2.0):
        an = Analyzer(release=rel)
        feed_chunks(an, tone(60, 0.5))
        feed_chunks(an, np.zeros(int(0.3 * SR), dtype=np.float32))
        out[rel] = an.features()["low"]
    assert out[0.05] < 0.1 < out[2.0]


# ---- automatic gain --------------------------------------------------------

def pattern(amp, dur=6.0):
    x = np.zeros(int(dur * SR), dtype=np.float32)
    x += place(dur, np.arange(0.2, dur, 0.5), kick_burst() / 0.8 * amp)
    x += place(dur, np.arange(0.45, dur, 0.5), hat_burst() / 0.5 * amp)
    return x


def mean_bands(x, keys=("low", "high")):
    an = Analyzer()
    acc, n = {k: 0.0 for k in keys}, 0
    for i in range(0, len(x), 512):
        an.feed(x[i:i + 512])
        if i > 3 * SR:
            f = an.features()
            for k in keys:
                acc[k] += f[k]
            n += 1
    return {k: v / n for k, v in acc.items()}


def test_auto_gain_quiet_matches_loud():
    loud = mean_bands(pattern(0.8))
    quiet = mean_bands(pattern(0.8 * 10 ** (-30 / 20)))
    assert loud["low"] > 0.15 and loud["high"] > 0.15
    for k in loud:
        assert quiet[k] == pytest.approx(loud[k], abs=0.15), (k, loud, quiet)


def test_auto_gain_recovers_after_loud_to_quiet():
    an = Analyzer(gain_window=1.0)
    feed_chunks(an, tone(60, 2.0, amp=0.8))
    quiet = tone(60, 6.0, amp=0.8 * 10 ** (-30 / 20))
    vals = []
    for i in range(0, len(quiet), 512):
        an.feed(quiet[i:i + 512])
        if i > 5 * SR:
            vals.append(an.features()["low"])
    assert np.mean(vals) > 0.5


def test_silence_is_not_amplified():
    an = Analyzer()
    feed_chunks(an, (np.random.default_rng(2).standard_normal(SR * 3) * 1e-5).astype(np.float32))
    f = an.features()
    assert f["low"] < 0.1 and f["mid"] < 0.1 and f["high"] < 0.1


# ---- onsets ----------------------------------------------------------------

def test_kick_train_120bpm():
    an = Analyzer()
    times_true = np.arange(0.25, 8.0, 0.5)
    x = place(8.0, times_true, kick_burst())
    det = detect_times(an, x, "kick")
    assert 14 <= len(det) <= 17
    errs = []
    for d in det:
        j = np.argmin(np.abs(times_true - d))
        errs.append(d - times_true[j])
    assert max(abs(e) for e in errs) < 0.030, errs
    assert an.onset_count("snare") == 0
    assert an.onset_count("hat") == 0


def test_hat_bursts_fire_hat():
    an = Analyzer()
    times_true = np.arange(0.25, 4.0, 0.25)
    x = place(4.0, times_true, hat_burst())
    det = detect_times(an, x, "hat")
    assert len(det) >= int(0.8 * len(times_true))
    assert an.onset_count("kick") == 0


def test_min_gap_limits_rate():
    an = Analyzer()
    x = place(2.0, np.arange(0.2, 1.9, 0.03), hat_burst(0.02))
    feed_chunks(an, x)
    assert an.onset_count("hat") <= 2.0 / 0.08 + 1


def test_features_is_read_only_pulse_and_counters():
    clk = [100.0]
    an = Analyzer(now=lambda: clk[0])
    feed_chunks(an, np.zeros(SR // 2, dtype=np.float32))
    f0 = an.features()
    assert f0["kick"] == 0.0 and f0["kick_n"] == 0.0 and an.onset_count("kick") == 0
    feed_chunks(an, place(0.4, [0.05], kick_burst()))
    assert an.onset_count("kick") == 1
    f1, f2 = an.features(), an.features()         # a second reader must see the same thing
    assert f1["kick_n"] == f2["kick_n"] == 1.0 and f1["onset_n"] == 1.0
    assert f1["kick"] == f2["kick"] == pytest.approx(1.0, abs=1e-6) and f1["onset"] == pytest.approx(1.0, abs=1e-6)
    clk[0] += 0.06
    assert an.features()["kick"] == pytest.approx(0.5, abs=0.05)
    assert an.features()["kick_n"] == 1.0          # reading never consumes the count
    clk[0] += 0.10
    f3 = an.features()
    assert f3["kick"] == 0.0 and f3["onset"] == 0.0 and f3["kick_n"] == 1.0
    feed_chunks(an, place(0.4, [0.05], kick_burst()))
    assert an.onset_count("kick") == 2
    f4 = an.features()
    assert f4["kick_n"] == 2.0 and f4["kick"] > 0.9


def test_counters_monotonic_whole_floats():
    an = Analyzer()
    last = {k: 0.0 for k in ("kick_n", "snare_n", "hat_n", "onset_n")}
    x = place(3.0, np.arange(0.25, 3.0, 0.5), kick_burst()) + place(3.0, np.arange(0.4, 3.0, 0.5), hat_burst())
    for i in range(0, len(x), 512):
        an.feed(x[i:i + 512])
        f = an.features()
        for k in last:
            assert isinstance(f[k], float) and f[k] == int(f[k]) and f[k] >= last[k], k
            last[k] = f[k]
    assert last["kick_n"] >= 4 and last["hat_n"] >= 4
    assert last["onset_n"] >= max(last["kick_n"], last["hat_n"])


def test_onset_count_rejects_unknown_name():
    with pytest.raises(KeyError):
        Analyzer().onset_count("cowbell")


def test_flux_rises_on_attack():
    an = Analyzer()
    feed_chunks(an, np.zeros(SR // 4, dtype=np.float32))
    base = an.features()["flux"]
    peak = 0.0
    for i in range(0, SR // 4, 512):
        an.feed(tone(2000, 0.25)[i:i + 512] if False else (0.5 * np.random.default_rng(i).standard_normal(512)).astype(np.float32))
        peak = max(peak, an.features()["flux"])
    assert peak > base + 0.1


# ---- silence ---------------------------------------------------------------

def test_silence_after_two_seconds_and_recovery():
    an = Analyzer()
    feed_chunks(an, np.zeros(int(1.5 * SR), dtype=np.float32))
    assert an.features()["silence"] == 0.0
    feed_chunks(an, np.zeros(int(1.0 * SR), dtype=np.float32))
    assert an.features()["silence"] == 1.0
    feed_chunks(an, tone(440, 0.2))
    assert an.features()["silence"] == 0.0


def test_signal_resets_silence_timer():
    an = Analyzer()
    feed_chunks(an, np.zeros(int(1.5 * SR), dtype=np.float32))
    feed_chunks(an, tone(440, 0.2))
    feed_chunks(an, np.zeros(int(1.5 * SR), dtype=np.float32))
    assert an.features()["silence"] == 0.0


# ---- chunking --------------------------------------------------------------

def test_chunk_size_invariance():
    rng = np.random.default_rng(3)
    dur = 0.5
    x = (0.3 * rng.standard_normal(int(dur * SR))).astype(np.float32)
    x += place(dur, [0.1, 0.3], kick_burst())
    ref = None
    for chunk in (4800, 2400, 7, 1):   # every chunk is within the 100 ms per-feed cap
        an = Analyzer(now=lambda: 0.0)       # pulses use wall time, so pin the clock
        for i in range(0, len(x), chunk):
            an.feed(x[i:i + chunk])
        f = an.features()
        counts = [an.onset_count(n) for n in ("kick", "snare", "hat", "onset")]
        if ref is None:
            ref = (f, counts)
            continue
        for k in KEYS:
            assert f[k] == pytest.approx(ref[0][k], abs=1e-6), (chunk, k)
        assert counts == ref[1]


# ---- threading and speed ---------------------------------------------------

def test_threads_feed_and_read_concurrently():
    an = Analyzer()
    stop = threading.Event()
    errors = []

    def writer():
        rng = np.random.default_rng(4)
        try:
            while not stop.is_set():
                an.feed(rng.uniform(-1, 1, int(rng.integers(1, 3000))).astype(np.float32))
        except Exception as ex:   # noqa: BLE001
            errors.append(ex)

    def reader():
        try:
            while not stop.is_set():
                check_valid(an.features())
                an.spectrum()
                an.onset_count("kick")
        except Exception as ex:   # noqa: BLE001
            errors.append(ex)

    ths = [threading.Thread(target=writer), threading.Thread(target=reader), threading.Thread(target=reader)]
    for t in ths:
        t.start()
    time.sleep(1.0)
    stop.set()
    for t in ths:
        t.join(5)
    assert not errors, errors[:1]


def test_feed_cost_per_block():
    # the capture delivers 512-frame blocks; about 0.2 to 0.3 ms each on an idle laptop (onset detector included).
    # The bound is loose so a busy test machine does not fail it; it catches an order-of-magnitude regression.
    an = Analyzer()
    x = (0.3 * np.random.default_rng(5).uniform(-1, 1, 512 * 600)).astype(np.float32)
    an.feed(x[:512])
    t0 = time.perf_counter()
    for i in range(1, 600):
        an.feed(x[i * 512:(i + 1) * 512])
    mean_ms = (time.perf_counter() - t0) / 599 * 1000
    assert mean_ms < 2.0, mean_ms


# ---- loopback source (no real device) ---------------------------------------

def test_loopback_constructs_and_stops_without_start():
    src = LoopbackSource(Analyzer(), log=lambda *a: None)
    src.stop()
    src.stop()


def test_loopback_feeds_from_injected_capture():
    an = Analyzer()
    seen = threading.Event()

    def capture(device, stop, feed, sample_rate):
        for _ in range(20):
            feed(tone(60, 0.1))
        seen.set()
        stop.wait(5)

    src = LoopbackSource(an, log=lambda *a: None, capture=capture)
    src.start()
    assert seen.wait(5)
    src.stop()
    assert an.features()["low"] > 0.3


def test_loopback_taps_get_every_block_with_its_capture_time_and_the_analyser_still_gets_it():
    an = Analyzer()
    got, done = [], threading.Event()
    clock = iter(i * 0.01 for i in range(1000))

    def capture(device, stop, feed, sample_rate):
        for _ in range(20):
            feed(tone(60, 0.01))
        done.set()
        stop.wait(5)

    src = LoopbackSource(an, log=lambda *a: None, capture=capture, tap_clock=lambda: next(clock))
    src.taps.append(lambda block, t: got.append((len(block), t)))
    src.start()
    assert done.wait(5)
    src.stop()
    assert [n for n, _ in got] == [480] * 20
    assert [t for _, t in got] == pytest.approx([i * 0.01 for i in range(20)])
    assert an.features()["low"] > 0.3


def test_a_failing_tap_is_logged_once_and_never_stops_capture_analysis_or_other_taps():
    an, logs, got, done = Analyzer(), [], [], threading.Event()

    def capture(device, stop, feed, sample_rate):
        for _ in range(10):
            feed(tone(60, 0.05))
        done.set()
        stop.wait(5)

    def bad(block, t):
        raise RuntimeError("recorder gone")

    src = LoopbackSource(an, log=lambda *a: logs.append(a), capture=capture)
    src.taps.extend([bad, lambda block, t: got.append(t)])
    src.start()
    assert done.wait(5)
    src.stop()
    assert len(got) == 10 and len(logs) == 1 and "tap" in logs[0][0]
    assert an.features()["low"] > 0.3


def test_loopback_failure_logs_once_and_does_not_raise():
    logs = []

    def capture(device, stop, feed, sample_rate):
        raise RuntimeError("no device")

    src = LoopbackSource(Analyzer(), log=lambda *a: logs.append(a), capture=capture)
    src.start()
    time.sleep(0.2)
    src.stop()
    assert len(logs) == 1
    check_valid(src.analyzer.features())


def test_list_devices_never_raises():
    class Spk:
        name = "Fake Speakers"
        id = "x"

    class FakeSc:
        @staticmethod
        def all_speakers():
            return [Spk()]

    assert list_devices(sc=FakeSc) == ["Fake Speakers"]
    assert list_devices(sc=object()) == []


# ---- B: no kicks on steady input ---------------------------------------------

def white(amp, dur, seed=7):
    return (amp * np.random.default_rng(seed).standard_normal(int(dur * SR))).astype(np.float32)


def pink(amp, dur, seed=8):
    n = int(dur * SR)
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1]
    x = np.fft.irfft(spec / np.sqrt(f), n)
    return (amp * x / x.std()).astype(np.float32)


def tremolo_tone(freq, dur, depth, amp=0.5):
    t = t_axis(dur)
    return (amp * (1 + depth * np.sin(2 * np.pi * 2.0 * t)) / (1 + depth) * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def kick_counts(x, name="kick"):
    """(onsets inside the first 300 ms, onsets after that)."""
    an = Analyzer()
    early = None
    for i in range(0, len(x), 512):
        an.feed(x[i:i + 512])
        if early is None and i + 512 >= int(0.3 * SR):
            early = an.onset_count(name)
    return early, an.onset_count(name) - early


STEADY = {
    "white_0.01": lambda: white(0.01, 3.0),
    "white_0.02": lambda: white(0.02, 3.0),
    "white_0.1": lambda: white(0.1, 3.0),
    "white_0.3": lambda: white(0.3, 3.0),
    "silence_then_white": lambda: np.concatenate([np.zeros(SR, np.float32), white(0.1, 1.0)]),
    "tone_60": lambda: tone(60, 3.0),
    "tremolo_50": lambda: tremolo_tone(55, 3.0, 0.5),
    "tremolo_80": lambda: tremolo_tone(55, 3.0, 0.8),
    "pink_0.02": lambda: pink(0.02, 3.0),
    "pink_0.1": lambda: pink(0.1, 3.0),
}


@pytest.mark.parametrize("case", list(STEADY))
def test_steady_input_does_not_fire_kick(case):
    x = STEADY[case]()
    if case == "silence_then_white":
        early, late = kick_counts(x)
        assert early + late <= 1 + 0   # the noise start itself may count once
        return
    early, late = kick_counts(x)
    assert early <= 1, (case, early)
    assert late == 0, (case, late)


def test_kick_train_over_steady_noise_still_detected():
    # noise rms is 12 dB below the kick peak amplitude (0.8)
    noise_amp = 0.8 * 10 ** (-12 / 20)
    dur = 8.0
    times_true = np.arange(1.25, dur, 0.5)       # the gain needs about a second to settle on the noise
    x = place(dur, times_true, kick_burst()) + white(noise_amp, dur, seed=11)
    an = Analyzer()
    det = detect_times(an, x, "kick")
    assert len([d for d in det if d < 1.0]) <= 1       # the noise start itself
    det = [d for d in det if d >= 1.0]
    assert 12 <= len(det) <= 15, len(det)       # about 2 per second (13 kicks)
    errs = [abs(d - times_true[np.argmin(np.abs(times_true - d))]) for d in det]
    assert max(errs) < 0.05, errs


# ---- A: contract keys -------------------------------------------------------

def test_new_keys_present():
    f = Analyzer().features()
    for k in ("kick_n", "snare_n", "hat_n", "onset_n", "stale"):
        assert k in f and isinstance(f[k], float), k
    assert f["stale"] == 0.0


# ---- C: stale input ------------------------------------------------------------

def test_values_decay_when_samples_stop():
    clk = [50.0]
    an = Analyzer(now=lambda: clk[0])
    feed_chunks(an, tone(60, 1.0))
    f = an.features()
    assert f["low"] > 0.6 and f["stale"] == 0.0 and f["level"] > 0.3
    clk[0] += 0.10
    assert an.features()["stale"] == 0.0
    assert an.features()["low"] == pytest.approx(f["low"], abs=1e-6)
    clk[0] += 0.10                                   # 0.20 s since the last feed
    g = an.features()
    assert g["stale"] == 1.0 and g["low"] < f["low"]
    clk[0] += 0.60
    h = an.features()
    assert h["low"] < 0.05 * f["low"] and h["level"] < 0.05 and h["flux"] < 0.05 and h["silence"] == 0.0
    clk[0] += 1.5                                    # 2.2 s without samples
    assert an.features()["silence"] == 1.0
    feed_chunks(an, tone(60, 0.3))
    r = an.features()
    assert r["stale"] == 0.0 and r["silence"] == 0.0 and r["low"] > 0.3


def test_pulses_decay_when_stale_and_counters_stay():
    clk = [0.0]
    an = Analyzer(now=lambda: clk[0])
    feed_chunks(an, np.zeros(SR // 4, dtype=np.float32))
    feed_chunks(an, place(0.4, [0.05], kick_burst()))
    clk[0] += 0.05
    assert an.features()["kick"] > 0.3
    clk[0] += 5.0
    f = an.features()
    assert f["kick"] == 0.0 and f["kick_n"] == 1.0


def test_default_clock_is_monotonic_and_not_stale_while_feeding():
    an = Analyzer()
    feed_chunks(an, tone(100, 0.2))
    assert an.features()["stale"] == 0.0


def test_loopback_restarts_with_backoff():
    waits, calls = [], []
    state = {"n": 0}
    done = threading.Event()

    def capture(device, stop, feed, sample_rate):
        state["n"] += 1
        calls.append(state["n"])
        if state["n"] <= 6:
            raise RuntimeError("device gone")
        feed(tone(60, 0.1))
        done.set()
        stop.wait(5)

    def wait(stop, seconds):
        waits.append(seconds)
        return stop.is_set()

    src = LoopbackSource(Analyzer(), log=lambda *a: None, capture=capture, wait=wait)
    src.start()
    assert done.wait(5)
    src.stop()
    assert waits[:6] == [1.0, 2.0, 4.0, 8.0, 10.0, 10.0]
    assert state["n"] == 7


def test_loopback_restarts_after_clean_return_and_stop_interrupts_wait():
    state = {"n": 0}
    second = threading.Event()

    def capture(device, stop, feed, sample_rate):
        state["n"] += 1
        if state["n"] == 2:
            second.set()
            stop.wait(5)

    src = LoopbackSource(Analyzer(), log=lambda *a: None, capture=capture, wait=lambda stop, s: stop.is_set())
    src.start()
    assert second.wait(5)
    t0 = time.perf_counter()
    src.stop()
    assert time.perf_counter() - t0 < 1.0


def test_default_capture_returns_when_default_speaker_changes():
    from stage.audio import _default_capture

    class Spk:
        def __init__(self, name):
            self.name = name

    class Rec:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def record(self, numframes):
            return np.zeros((numframes, 2), dtype=np.float32)

    class Mic:
        def recorder(self, **kw):
            return Rec()

    class FakeSc:
        def __init__(self):
            self.calls = 0

        def default_speaker(self):
            self.calls += 1
            return Spk("Speakers A" if self.calls <= 2 else "Projector HDMI")

        def get_microphone(self, id, include_loopback):
            return Mic()

        def all_speakers(self):
            return []

    clk = [0.0]

    def tick():
        clk[0] += 0.5
        return clk[0]

    fed = []
    stop = threading.Event()
    _default_capture(None, stop, fed.append, SR, sc=FakeSc(), check_every=1.0, clock=tick)
    assert 0 < len(fed) < 100 and not stop.is_set()


# ---- D: bounded work per feed ---------------------------------------------------

def test_burst_feed_is_capped_and_counted():
    an = Analyzer()
    x = white(0.2, 4.0)
    t0 = time.perf_counter()
    an.feed(x)
    dt = time.perf_counter() - t0
    assert dt < 0.030, dt
    assert 4.0 * SR * 0.9 - 0.1 * SR * 1.2 < an.dropped <= 4.0 * SR - 0.1 * SR + 1
    an2 = Analyzer()
    feed_chunks(an2, x[: SR // 10], chunk=len(x))
    assert an2.dropped == 0


def test_features_never_waits_on_analysis_lock():
    an = Analyzer()
    feed_chunks(an, tone(60, 0.3))
    out = {}

    def reader():
        out["f"] = an.features()
        out["c"] = an.onset_count("kick")
        out["s"] = an.spectrum()

    with an._lock:                       # simulate a feed in progress
        t = threading.Thread(target=reader)
        t.start()
        t.join(1.0)
        assert not t.is_alive(), "features() blocked on the analysis lock"
    assert out["f"]["low"] > 0.3


# ---- E: silence gates the bands ---------------------------------------------------

def test_hiss_does_not_light_bands_while_silent():
    an = Analyzer()
    feed_chunks(an, white(10 ** (-60 / 20), 4.0))
    f = an.features()
    assert f["silence"] == 1.0
    for k in ["low", "mid", "high"] + [f"band{i}" for i in range(8)]:
        assert f[k] == 0.0, (k, f[k])
    feed_chunks(an, tone(440, 0.3))
    assert an.features()["mid"] > 0.3          # and it comes back immediately


# ---- F: input handling and sample rates -----------------------------------------

def test_int16_scaled_not_clipped():
    x = tone(1000, 0.5, amp=0.3)
    a, b, c = Analyzer(now=lambda: 0.0), Analyzer(now=lambda: 0.0), Analyzer(now=lambda: 0.0)   # no staleness
    feed_chunks(a, x)
    feed_chunks(b, (x * 32768).astype(np.float32))                  # float holding int16 values
    feed_chunks(c, (x * 32768).astype(np.int16))
    fa = a.features()
    for other in (b, c):
        fo = other.features()
        for k in ("level", "mid", "band4"):
            assert fo[k] == pytest.approx(fa[k], abs=0.02), k
    # a clipped int16 tone would be a square wave with a loud harmonic series: check harmonics stay small
    assert b.features()["high"] < 0.2


def test_channels_first_is_read_as_time_on_the_longer_axis():
    x = tone(500, 0.1)
    a, b, c = Analyzer(now=lambda: 0.0), Analyzer(now=lambda: 0.0), Analyzer(now=lambda: 0.0)   # fixed clock: no wall-time decay
    feed_chunks(a, x)
    b.feed(np.stack([x, x], axis=0))        # (2, n)
    c.feed(np.stack([x, x], axis=1))        # (n, 2)
    fa, fb, fc = a.features(), b.features(), c.features()
    for k in KEYS:
        assert fb[k] == pytest.approx(fa[k], abs=1e-5), k
        assert fc[k] == pytest.approx(fa[k], abs=1e-5), k


@pytest.mark.parametrize("sr", [44100, 22050])
def test_other_sample_rates_map_bands(sr):
    t = np.arange(int(sr * 1.0)) / sr
    an = Analyzer(sample_rate=sr)
    feed_chunks(an, (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32))
    f = an.features()
    assert max(range(8), key=lambda i: f[f"band{i}"]) in (3, 4) and f["mid"] > 0.6
    an = Analyzer(sample_rate=sr)
    feed_chunks(an, (0.5 * np.sin(2 * np.pi * 60 * t)).astype(np.float32))
    assert an.features()["low"] > 0.6 and an.features()["high"] < 0.15
    an = Analyzer(sample_rate=sr)
    feed_chunks(an, (0.5 * np.sin(2 * np.pi * 6000 * t)).astype(np.float32))
    f = an.features()
    assert f["high"] > 0.6 and max(range(8), key=lambda i: f[f"band{i}"]) in (5, 6)


def test_bands_above_nyquist_read_zero():
    sr = 12000                                       # Nyquist 6 kHz: band7 (7.9-16 kHz) is entirely above it
    an = Analyzer(sample_rate=sr)
    feed_chunks(an, (0.3 * np.random.default_rng(3).standard_normal(sr * 2)).astype(np.float32))
    f = an.features()
    assert f["band7"] == 0.0
    assert f["band6"] > 0.2


# ---------------------------------------------------------------- review 2026-12-06 (L1)

def test_a_python_list_of_numpy_uint8_scalars_is_accepted():
    an = Analyzer(now=lambda: 0.0)
    an.feed([np.uint8(128), np.uint8(255), np.uint8(0)] * 400)      # used to raise AttributeError on samples.dtype
    check_valid(an.features())


def test_spectrum_returns_exactly_64_bands_at_common_settings():
    for sr, block in ((48000, 1024), (44100, 1024), (48000, 2048), (22050, 512)):
        an = Analyzer(sample_rate=sr, block=block)
        assert len(an.spectrum()) == 64, (sr, block)


# ---- G: onset rework 2026-12-06: nothing fires on steady or sustained input -------------------------------

def chord_pad(dur, amp=0.3, seed=3):
    """Detuned saw chord with a slow attack, like a synth pad: sustained, no transients after the attack."""
    t = t_axis(dur)
    rng = np.random.default_rng(seed)
    x = np.zeros(t.size)
    for f in (220.0, 277.2, 329.6, 440.0):
        for det in (-0.1, 0.0, 0.1):
            ff = f * 2 ** (det / 12)
            for k in range(1, 30):
                if ff * k > 12000:
                    break
                x += np.sin(2 * np.pi * ff * k * t + rng.uniform(0, 6.3)) / k
    x *= np.minimum(t / 0.3, 1.0)
    return (amp * x / np.abs(x).max()).astype(np.float32)


def distorted_chord(dur, amp=0.5):
    t = t_axis(dur)
    x = sum(np.sin(2 * np.pi * f * t) for f in (82.4, 123.5, 164.8))
    return (amp * np.tanh(5 * x)).astype(np.float32)


SUSTAINED = dict(STEADY, pad=lambda: chord_pad(4.0), distorted_guitar=lambda: distorted_chord(4.0),
                 vibrato_tone=lambda: (0.4 * np.sin(2 * np.pi * 440 * t_axis(4.0)
                                                    + 3 * np.sin(2 * np.pi * 5.5 * t_axis(4.0)))).astype(np.float32))


@pytest.mark.parametrize("case", list(SUSTAINED))
@pytest.mark.parametrize("name", ["snare", "hat", "kick"])
def test_steady_or_sustained_input_fires_nothing_after_its_start(case, name):
    x = SUSTAINED[case]()
    an = Analyzer()
    early = None
    for i in range(0, len(x), 512):
        an.feed(x[i:i + 512])
        if early is None and i + 512 >= int(0.5 * SR):
            early = an.onset_count(name)
    if case == "silence_then_white":                 # the noise starting after 1 s of silence may count once
        assert an.onset_count(name) <= 1, (case, name, an.onset_count(name))
        return
    assert early <= 1, (case, name, early)
    assert an.onset_count(name) - early == 0, (case, name, an.onset_count(name) - early)


def test_kick_train_over_pad_fires_kick_and_not_snare():
    dur = 8.0
    times_true = np.arange(1.0, dur, 0.5)
    x = place(dur, times_true, kick_burst()) + chord_pad(dur, amp=0.15)
    an = Analyzer()
    det = [d for d in detect_times(an, x, "kick") if d >= 0.9]
    assert len(det) >= int(0.8 * len(times_true)), len(det)
    assert an.onset_count("snare") <= 1


# ---- H: tempo assist ------------------------------------------------------------------------------------

def test_tempo_keys_present_and_zero_without_input():
    f = Analyzer().features()
    assert f["tempo"] == 0.0 and f["tempo_confidence"] == 0.0 and f["beat_phase_est"] == 0.0


def test_tempo_estimate_on_a_kick_and_hat_pattern():
    dur, bpm = 12.0, 124.0
    beat = 60.0 / bpm
    x = place(dur, np.arange(0.2, dur, beat), kick_burst()) + place(dur, np.arange(0.2 + beat / 2, dur, beat), hat_burst())
    an = Analyzer(now=lambda: 0.0)
    feed_chunks(an, x)
    f = an.features()
    assert abs(f["tempo"] - bpm) / bpm < 0.02, f["tempo"]
    assert f["tempo_confidence"] > 0.3
    # the phase estimate points at the kicks: the last kick was at k * beat + 0.2
    last_kick = 0.2 + np.floor((dur - 0.2) / beat) * beat
    expect = ((dur - last_kick) / beat) % 1.0
    err = min(abs(f["beat_phase_est"] - expect), 1 - abs(f["beat_phase_est"] - expect))
    assert err < 0.15, (f["beat_phase_est"], expect)


def test_tempo_is_optional_and_cheap_to_turn_off():
    an = Analyzer(tempo=False)
    feed_chunks(an, place(6.0, np.arange(0.2, 6.0, 0.5), kick_burst()))
    assert an.features()["tempo"] == 0.0


# ---- I: beat-phase prior for the kick (follow-up 2026-12-06) -----------------------------------------------

def four_on_floor(dur, bpm, kick_gain=1.0, start=0.2):
    beat = 60.0 / bpm
    x = place(dur, np.arange(start, dur, beat), kick_burst() * kick_gain)
    x += place(dur, np.arange(start + beat / 2, dur, beat), hat_burst())
    return x


def test_kick_threshold_is_lowered_only_near_expected_beats_when_tempo_is_confident():
    bpm = 126.0
    an = Analyzer(now=lambda: 0.0)
    base = float(an.thresholds[0])
    assert an.kick_threshold_at(1.0) == base                      # no tempo yet: plain threshold
    feed_chunks(an, four_on_floor(10.0, bpm))
    te = an._tempo
    assert te.conf >= an.beat_prior_conf and abs(te.bpm - bpm) / bpm < 0.02
    period = 60.0 / bpm
    on_beat = te.last_beat + 4 * period + 0.015
    assert an.kick_threshold_at(on_beat) == pytest.approx(base * an.beat_prior)
    assert an.kick_threshold_at(on_beat + period / 2) == base     # off-beat: unchanged
    off = Analyzer(now=lambda: 0.0, beat_prior=1.0)
    feed_chunks(off, four_on_floor(10.0, bpm))
    assert off.kick_threshold_at(on_beat) == float(off.thresholds[0])


def test_beat_prior_never_fires_kicks_in_a_drum_free_breakdown():
    bpm, dur = 128.0, 9.0
    drums = four_on_floor(dur, bpm)
    breakdown = chord_pad(7.0, amp=0.3) + tone(55, 7.0, amp=0.2)      # pad and a held bass note: no low onsets
    x = np.concatenate([drums, breakdown])
    an = Analyzer()
    detect = detect_times(an, x, "kick")
    late = [t for t in detect if t > dur + 0.6]
    assert late == [], late
    assert len([t for t in detect if t < dur]) >= 12                     # the drums before it were seen


def test_beat_prior_does_not_add_kicks_where_there_are_none():
    # kicks only on beats 1 and 3 after the tempo locked on four-on-the-floor: beats 2 and 4 must stay silent
    bpm = 128.0
    beat = 60.0 / bpm
    first = four_on_floor(8.0, bpm)
    times2 = np.arange(0.2, 6.0, 2 * beat)
    second = place(6.0, times2, kick_burst()) + place(6.0, np.arange(0.2 + beat / 2, 6.0, beat), hat_burst())
    an = Analyzer()
    det = [t - 8.0 for t in detect_times(an, np.concatenate([first, second]), "kick") if t > 8.1]
    assert len(det) <= len(times2) + 1, (len(det), len(times2))
    for t in det:
        assert np.min(np.abs(times2 - t)) < 0.05, t


def clap_burst(seed=0, dur=0.25):
    """Four quick noise bursts 0.9-6 kHz and a 0.15 s tail, like a drum-machine clap."""
    n = int(dur * SR)
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    spec[(f < 900) | (f > 6000)] = 0
    noise = np.fft.irfft(spec, n)
    t = t_axis(dur)
    env = np.zeros(n)
    for d in (0.0, 0.009, 0.019, 0.03):
        env = np.maximum(env, np.where(t >= d, np.exp(-(t - d) / 0.006), 0.0))
    env = np.maximum(env, 0.6 * np.exp(-t / 0.15))
    return (0.7 * noise / np.abs(noise).max() * env).astype(np.float32)


def test_kick_and_clap_together_fire_both_classes():
    # the classes are independent outputs (one sigmoid each): a clap on a kick, as on beats 2 and 4 in house
    # and trance, must count as a kick AND a snare
    bpm, dur = 126.0, 8.0
    beat = 60.0 / bpm
    kicks = np.arange(0.3, dur - 0.3, beat)
    claps = kicks[1::2]
    x = place(dur, kicks, kick_burst()) + place(dur, claps, clap_burst())
    an = Analyzer()
    kd, sd = [], []
    last = {"kick": 0, "snare": 0}
    for i in range(0, len(x), 512):
        an.feed(x[i:i + 512])
        for name, out in (("kick", kd), ("snare", sd)):
            c = an.onset_count(name)
            out += [(i + 512) / SR] * (c - last[name])
            last[name] = c
    hit_k = sum(np.min(np.abs(np.array(kd) - t)) < 0.05 for t in claps) if kd else 0
    hit_s = sum(np.min(np.abs(np.array(sd) - t)) < 0.05 for t in claps) if sd else 0
    assert hit_k >= 0.8 * len(claps), (hit_k, len(claps))
    assert hit_s >= 0.8 * len(claps), (hit_s, len(claps))
    assert len(sd) <= len(claps) + 1                                  # no snare on the kick-only beats


# ---- review 2026-12-10 A-1: the sound library's "data discontinuity" warnings are counted, not printed -------------
import warnings  # noqa: E402

FAKE_SOUNDCARD = '''
import warnings


class SoundcardRuntimeWarning(RuntimeWarning):
    pass


warnings.simplefilter('always', SoundcardRuntimeWarning)      # what the real library does when it is imported


def glitch():
    warnings.warn("data discontinuity in recording", SoundcardRuntimeWarning)


def other():
    warnings.warn("something else", SoundcardRuntimeWarning)
'''


@pytest.fixture
def fake_soundcard(tmp_path, monkeypatch):
    """A stand-in `soundcard` package (no device is ever opened), imported fresh, inside a private warnings state.
    `shown` collects what would have been printed on the console."""
    (tmp_path / "soundcard").mkdir()
    (tmp_path / "soundcard" / "__init__.py").write_text(FAKE_SOUNDCARD, encoding="utf-8")
    for name in [m for m in sys.modules if m == "soundcard" or m.startswith("soundcard.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    shown = []
    with warnings.catch_warnings():
        warnings.resetwarnings()
        warnings.showwarning = lambda message, category, *a, **k: shown.append((str(message), category))
        yield shown
    sys.modules.pop("soundcard", None)


def test_capture_glitches_are_counted_and_never_reach_the_console(fake_soundcard):
    from stage import audio
    sc = audio._import_soundcard()
    assert sc.__file__ and "site-packages" not in sc.__file__               # the stand-in, not the real library
    n0 = audio.discontinuities()
    for _ in range(5):
        sc.glitch()
    assert fake_soundcard == [] and audio.discontinuities() == n0 + 5


def test_other_warnings_still_show(fake_soundcard):
    from stage import audio
    sc = audio._import_soundcard()
    n0 = audio.discontinuities()
    sc.other()                                                              # the library's, but not a glitch
    warnings.warn("unrelated", UserWarning)
    assert [m for m, _ in fake_soundcard] == ["something else", "unrelated"] and audio.discontinuities() == n0


def test_opening_the_device_list_later_changes_nothing(fake_soundcard):
    """The old filter was put in front again by every later import (the input picker), so whether the console was
    quiet depended on what had been clicked."""
    from stage import audio, audio_input
    sc = audio._import_soundcard()
    n_filters = len(warnings.filters)
    n0 = audio.discontinuities()
    for _ in range(3):
        assert audio_input._sc() is sc and audio._import_soundcard() is sc
        sc.glitch()
    assert fake_soundcard == [] and audio.discontinuities() == n0 + 3
    assert len(warnings.filters) == n_filters                               # nothing piles up


def test_the_default_capture_counts_glitches_of_a_fake_device(fake_soundcard):
    from stage import audio
    sc = audio._import_soundcard()
    stop = threading.Event()
    opened = {}

    class Rec:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def record(self, numframes):
            opened["numframes"] = numframes
            sc.glitch()
            return np.zeros((numframes, 2), np.float32)

    class Mic:
        def recorder(self, **kw):
            opened.update(kw)
            return Rec()

    class Spk:
        name = "Fake Speakers"
    sc.default_speaker = lambda: Spk()
    sc.all_speakers = lambda: [Spk()]
    sc.get_microphone = lambda id, include_loopback: Mic()
    fed = []

    def feed(block):
        fed.append(len(block))
        if len(fed) == 4:
            stop.set()
    n0 = audio.discontinuities()
    audio._default_capture(None, stop, feed, 48000, sc=sc)
    assert fed == [512] * 4 and audio.discontinuities() == n0 + 4 and fake_soundcard == []
    assert opened["numframes"] == 512 and opened["blocksize"] == 512         # the device buffer is as it was


# ---------------------------------------------------------------- a recording never waits for the analysis
class _SlowAnalyzer:
    sample_rate = 48000

    def __init__(self, takes=0.0):
        self.takes, self.got, self.gone = takes, [], []

    def feed(self, block):
        time.sleep(self.takes)
        self.got.append(np.array(block))

    def skipped(self, n):
        self.gone.append((sum(map(len, self.got)) + sum(g for _, g in self.gone), n))     # (where in the sound, how much)


def _numbered(n, blk=480):
    return [np.arange(i * blk, (i + 1) * blk, dtype=np.float32)[:, None] for i in range(n)]


def test_a_recording_gets_every_block_at_once_however_slow_the_analysis_is():
    """Half the time of a block went into the analysis, more on a busy computer, and the recording got the block after it: the sound
    card's buffer (a block or two) ran over meanwhile, and there were holes in what was recorded."""
    from stage.recorder import TapSource
    an, took, heard = _SlowAnalyzer(0.1), [], []

    def capture(device, stop, feed, sample_rate):
        for b in _numbered(40):
            t = time.perf_counter()
            feed(b)
            took.append(time.perf_counter() - t)
            time.sleep(0.005)
        stop.wait(5)
    src = LoopbackSource(an, log=lambda *a: None, capture=capture)
    tap = TapSource(src)
    tap.add(lambda b, t: heard.append(b))
    src.start()
    end = time.time() + 20
    while len(heard) < 40 and time.time() < end:
        time.sleep(0.01)
    src.stop()
    tap.close()
    assert np.array_equal(np.concatenate(heard), np.concatenate(_numbered(40))) and np.median(took) < 0.01
    x = np.concatenate(an.got)[:, 0]
    assert (np.diff(x) > 0).all() and x[-1] == 40 * 480 - 1, "it skips what it cannot follow and hears the newest"
    jumps = np.nonzero(np.diff(x) > 1)[0]
    assert an.gone and [(int(x[i]) + 1, int(x[i + 1] - x[i]) - 1) for i in jumps] == an.gone, "and is told of each gap in its place"


def test_without_a_recording_the_analysis_stays_on_the_capture_thread_and_the_order_holds_when_one_ends():
    from stage.recorder import TapSource
    an, who, blocks = _SlowAnalyzer(0.004), [], _numbered(30)
    real = an.feed
    an.feed = lambda b: (who.append((threading.current_thread(), len(b))), real(b))
    src = LoopbackSource(an, log=lambda *a: None)
    src._apart.lag = 10.0                                             # (a slow computer may skip some: not what this is about)
    tap, me = TapSource(src), threading.current_thread()
    src.taps.append(lambda b, t: None)                                # any other listener changes nothing
    for i, b in enumerate(blocks):
        if i == 10:
            tap.add(lambda b, t: None)
        if i == 20:
            tap.close()
        src._feed(b)
        time.sleep(0.006)
    src.stop()
    assert np.array_equal(np.concatenate(an.got), np.concatenate(blocks)), "every block once, in order"
    assert all(t is me for t, _ in who[:10]) and who[-1][0] is me and any(t is not me for t, _ in who)



# ---------------------------------------------------------------- sound that was left out is still time that went by
def _click_track(seconds, bpm=120.0):
    x, burst = np.zeros(int(seconds * SR)), kick_burst()
    for k in range(int(seconds * bpm / 60.0)):
        i = int(k * 60.0 / bpm * SR)
        x[i:i + burst.size] += burst[:x.size - i]
    return x


def _off_the_click(an, at, bpm=120.0):
    """How far the beat is from the click track's, in beats, when `at` seconds of it have gone by."""
    te = an._tempo
    return ((te.phase(an._on_hops * an._odt) - at * bpm / 60.0) + 0.5) % 1.0 - 0.5


@pytest.mark.parametrize("how", ["skipped", "one feed too long", "many small ones"])
def test_the_beat_stays_on_the_click_when_sound_is_left_out(how):
    """The tempo's phase counts the samples it was given: 200 ms left out moved the beat by 0.4 of a beat at 120, until the tempo had
    settled again. A recording on a busy laptop leaves some out, just when somebody films the show."""
    an, x, i, off, usual = Analyzer(sample_rate=SR, now=lambda: 0.0), _click_track(24), 0, [], []
    holes = {"skipped": [(12.1, 0.2)], "one feed too long": [(12.1, 0.3)], "many small ones": [(12.0 + 0.31 * k, 0.03) for k in range(20)]}[how]
    while i < x.size:
        if holes and i >= holes[0][0] * SR:
            n = int(holes.pop(0)[1] * SR)
            if how == "one feed too long":                            # it analyses the newest 100 ms of it
                before = an.dropped
                an.feed(x[i:i + n])
                assert an.dropped - before > 0.15 * SR
            else:
                an.skipped(n)
            i += n
        an.feed(x[i:i + 480])
        i += 480
        if i > 8 * SR:
            assert an._tempo.bpm == pytest.approx(120.0, rel=0.01), i / SR
            (usual if i < 12 * SR else off).append(_off_the_click(an, min(i, x.size) / SR))
    base = float(np.median(usual))
    assert np.abs(np.array(usual) - base).max() < 0.04 and np.abs(np.array(off) - base).max() < 0.05, (base, np.min(off), np.max(off))


def test_what_the_analysis_thread_leaves_out_is_told_in_its_place():
    import stage.audio as A
    heard, gate = [], threading.Event()

    class An:
        sample_rate = 48000

        def feed(self, b):
            gate.wait(10)
            heard.append(("feed", len(b)))

        def skipped(self, n):
            heard.append(("skipped", n))
    ap = A._Apart(An())                                               # 0.06 s may wait: six blocks
    ap.put(np.zeros((480, 1), np.float32))
    end = time.time() + 10
    while not ap.feeding and time.time() < end:                       # the first is being analysed, and that takes long
        time.sleep(0.001)
    for _ in range(16):
        ap.put(np.zeros((480, 1), np.float32))
    gate.set()
    ap.close()
    assert heard == [("feed", 480), ("skipped", 10 * 480), ("feed", 6 * 480)]
