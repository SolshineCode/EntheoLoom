"""stage.voice and stage.lyrics: the resampler, the smoothing and gate, the detector's threading and cost (fake
models), the Analyzer hand-off, and one check of the real voice model on synthetic sound (skipped when onnxruntime
or the model file is not installed). No device is opened and nothing is played or downloaded."""
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import lyrics as ly  # noqa: E402
from stage import voice as vo  # noqa: E402
from stage.audio import VOICE_KEYS, Analyzer  # noqa: E402
from stage.drivers import DriverRuntime, validate  # noqa: E402

SR = 48000


class FakeNow:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


class LoudIsVoice:
    """A fake model: a chunk louder than 0.1 RMS is a voice."""
    def __init__(self):
        self.calls, self.resets = 0, 0

    def __call__(self, chunk):
        self.calls += 1
        assert chunk.dtype == np.float32 and chunk.shape == (vo.CHUNK,)
        return 0.95 if float(np.sqrt(np.mean(chunk * chunk))) > 0.1 else 0.02

    def reset(self):
        self.resets += 1


def tone(seconds, hz=220.0, amp=0.5, sr=SR):
    t = np.arange(int(sr * seconds)) / sr
    return amp * np.sin(2 * np.pi * hz * t)


def feed_blocks(det, x, sr=SR, block=512):
    for i in range(0, len(x) - block + 1, block):
        det.push(x[i:i + block], sr)


def detector(**kw):
    model = LoudIsVoice()
    kw.setdefault("threaded", False)
    det = vo.VoiceDetector(model_factory=lambda: model, **kw)
    return det, model


# ------------------------------------------------------------------------------------------------- the resampler
@pytest.mark.parametrize("sr", [48000, 44100, 32000, 16000, 8000])
def test_resampler_gives_16k_at_the_right_length_and_level(sr):
    x = tone(1.0, 440.0, 0.5, sr)
    y = vo.Resampler(sr)(x)
    assert y.dtype == np.float32 and abs(len(y) - 16000) <= 2
    mid = y[2000:14000]
    assert float(np.sqrt(np.mean(mid * mid))) == pytest.approx(0.5 / math.sqrt(2), rel=0.03)
    k = int(np.argmax(np.abs(np.fft.rfft(mid * np.hanning(mid.size)))))
    assert k * 16000 / mid.size == pytest.approx(440.0, abs=3.0)


def test_resampler_does_not_depend_on_how_the_input_was_chunked():
    x = tone(0.5, 300.0) + 0.2 * np.random.default_rng(0).standard_normal(SR // 2)
    whole = vo.Resampler(SR)(x)
    rs = vo.Resampler(SR)
    parts = np.concatenate([rs(x[i:i + n]) for i, n in zip(np.cumsum([0, 100, 513, 7, 1024, 3000]), [100, 513, 7, 1024, 3000, len(x)])])
    assert len(parts) == len(whole) and np.allclose(parts, whole, atol=1e-5)


def test_resampler_removes_what_16k_cannot_carry():
    y = vo.Resampler(SR)(tone(0.5, 15000.0, 0.8))               # would fold down to 1 kHz without the low-pass
    assert float(np.sqrt(np.mean(y[1000:] ** 2))) < 0.01


# --------------------------------------------------------------------------------------------- smoothing and gate
def test_smoother_rises_fast_falls_slowly_and_stays_in_range():
    s = vo.VoiceSmoother(attack=0.05, release=0.3)
    v = [s.step(1.0, vo.CHUNK_DT)[0] for _ in range(3)]
    assert v[0] < v[1] < v[2] and v[2] > 0.8                    # about 100 ms to open
    down = [s.step(0.0, vo.CHUNK_DT)[0] for _ in range(3)]
    assert down[2] > 0.55 and all(0.0 <= x <= 1.0 for x in v + down)
    for bad in (float("nan"), float("inf"), -3.0, 7.0, None, "x"):
        val, _, _ = s.step(bad, vo.CHUNK_DT)
        assert 0.0 <= val <= 1.0 and math.isfinite(val)


def test_gate_has_hysteresis_and_a_short_hold():
    s = vo.VoiceSmoother(attack=0.0, release=0.0, on=0.5, off=0.35, hold=0.1)
    assert s.step(0.45, 0.032)[1] is False                      # under `on`: stays closed
    assert s.step(0.6, 0.032)[1] is True
    assert s.step(0.4, 0.032)[1] is True                        # between off and on: stays open
    assert s.step(0.2, 0.032)[1] is True                        # under `off` but inside the hold
    for _ in range(3):
        g = s.step(0.2, 0.032)[1]
    assert g is False
    assert s.step(0.45, 0.032)[1] is False


def test_voice_start_fires_once_and_only_after_enough_time_without_a_voice():
    s = vo.VoiceSmoother(attack=0.0, release=0.0, hold=0.0, start_gap=2.0)
    run = lambda p, seconds: [s.step(p, 0.032)[2] for _ in range(int(seconds / 0.032))]   # noqa: E731
    assert run(0.9, 1.0).count(True) == 1 and s.gate            # the very first voice counts
    assert not any(run(0.0, 1.0))
    assert run(0.9, 1.0).count(True) == 0                       # back after 1 s: the same passage, no new start
    assert not any(run(0.0, 2.5))
    started = run(0.9, 1.0)
    assert started.count(True) == 1 and started[0] is True      # on the step the gate opens


# ------------------------------------------------------------------------------------------------ the detector
def test_features_are_zero_before_any_sound_and_have_the_four_keys():
    det, _ = detector()
    f = det.features()
    assert set(f) == set(vo.VOICE_KEYS) == set(VOICE_KEYS) and all(v == 0.0 for v in f.values())
    assert det.status()["state"] == "off"


def test_a_loud_passage_opens_the_gate_counts_one_start_and_closes_again():
    now = FakeNow()
    det, model = detector(now=now)
    feed_blocks(det, np.zeros(SR // 2))
    assert det.features()["voice_on"] == 0.0 and model.calls == 0          # digital silence never reaches the model
    feed_blocks(det, tone(1.0))
    f = det.features()
    assert f["voice_on"] == 1.0 and f["voice"] > 0.9 and f["voice_start_n"] == 1.0 and f["voice_start"] > 0.0
    assert det.status()["state"] == "ready" and model.calls > 20
    now.t += 0.2
    assert det.features()["voice_start"] == 0.0                              # the pulse is 120 ms long
    feed_blocks(det, 0.001 * np.random.default_rng(0).standard_normal(SR))
    f = det.features()
    assert f["voice_on"] == 0.0 and f["voice"] < 0.1 and f["voice_start_n"] == 1.0
    feed_blocks(det, tone(0.5))
    assert det.features()["voice_start_n"] == 1.0                            # 1 s gap is under start_gap: no new start
    feed_blocks(det, np.zeros(3 * SR))
    feed_blocks(det, tone(0.5))
    assert det.features()["voice_start_n"] == 2.0


def test_values_fall_to_zero_when_the_audio_stops():
    now = FakeNow()
    det, _ = detector(now=now)
    feed_blocks(det, tone(1.0))
    assert det.features()["voice_on"] == 1.0
    now.t += 0.4
    assert det.features()["voice_on"] == 1.0
    now.t += 1.5
    f = det.features()
    assert f["voice_on"] == 0.0 and f["voice"] < 0.01


def test_listeners_get_every_16k_chunk_and_the_gate_and_a_broken_one_is_skipped():
    det, _ = detector()
    got = []
    det.listeners.append(lambda chunk, on: 1 / 0)
    det.listeners.append(lambda chunk, on: got.append((chunk.shape, chunk.dtype, on)))
    feed_blocks(det, tone(1.0))
    assert len(got) == det.chunks and 28 <= len(got) <= 32
    assert all(s == (vo.CHUNK,) and d == np.float32 for s, d, _ in got) and got[-1][2] is True


def test_missing_packages_switch_the_feature_off_with_a_sentence_and_never_raise():
    def missing():
        raise ImportError("No module named 'onnxruntime'")
    for threaded in (False, True):
        det = vo.VoiceDetector(model_factory=missing, threaded=threaded)
        feed_blocks(det, tone(0.2))
        t0 = time.monotonic()
        while det.status()["state"] != "unavailable" and time.monotonic() - t0 < 5.0:
            time.sleep(0.01)
        st = det.status()
        assert st["state"] == "unavailable" and "pip install onnxruntime" in st["detail"] and "--no-deps silero-vad" in st["detail"]
        feed_blocks(det, tone(0.2))
        assert all(v == 0.0 for v in det.features().values()) and len(det._q) == 0
        det.close()


def test_a_model_that_breaks_switches_the_feature_off_instead_of_raising():
    calls = []

    def model(chunk):
        calls.append(1)
        if len(calls) > 5:
            raise RuntimeError("boom")
        return 0.9
    det = vo.VoiceDetector(model_factory=lambda: model, threaded=False)
    feed_blocks(det, tone(1.0))
    st = det.status()
    assert st["state"] == "unavailable" and "boom" in st["detail"]
    f = det.features()
    assert f["voice"] == 0.0 and f["voice_on"] == 0.0
    an = Analyzer(voice=vo.VoiceDetector(model_factory=lambda: (_ for _ in ()).throw(ValueError("bad file")), threaded=False))
    an.feed(tone(0.1))
    assert an.features()["voice"] == 0.0 and "bad file" in an.voice.status()["detail"]


def test_switching_it_off_reads_zero_and_takes_no_audio():
    det, model = detector()
    feed_blocks(det, tone(0.5))
    det.set_enabled(False)
    n = model.calls
    feed_blocks(det, tone(0.5))
    assert model.calls == n and det.features()["voice_on"] == 0.0 and det.status()["state"] == "disabled"
    det.set_enabled(True)
    feed_blocks(det, tone(0.5))
    assert det.features()["voice_on"] == 1.0


def test_push_never_waits_for_a_slow_model_and_drops_the_oldest_blocks_when_behind():
    gate = threading.Event()

    def slow(chunk):
        gate.wait(5.0)                                     # the model is stuck
        return 0.9
    det = vo.VoiceDetector(model_factory=lambda: slow, queue_blocks=8, threaded=True)
    x = tone(2.0)
    costs = []
    for i in range(0, len(x) - 512, 512):
        t0 = time.perf_counter()
        det.push(x[i:i + 512], SR)
        costs.append(time.perf_counter() - t0)
    try:
        assert float(np.median(costs)) < 0.0005, np.median(costs)          # a queue append, well under half a millisecond
        assert sum(costs) < 0.25                                           # 2 s of audio pushed while the model hangs
        assert len(det._q) <= 8 and det.dropped >= (len(costs) - 8 - 4) * 512
    finally:
        gate.set()
        det.close()


def test_cost_per_block_on_the_worker_with_a_fake_model():
    det, model = detector()
    x = tone(4.0) + 0.1 * np.random.default_rng(3).standard_normal(4 * SR)
    costs = []
    for i in range(0, len(x) - 512, 512):
        det.push(x[i:i + 512], SR)
        costs.append(det.last_ms)
    # resampling 512 samples and the gate arithmetic: measured about 0.05 ms; the model itself (Silero, one CPU
    # thread) adds about 1 ms every third block and is not part of this number
    assert float(np.median(costs)) < 1.0, np.median(costs)
    assert model.calls == det.chunks > 100


def test_threaded_detector_reaches_the_same_answer():
    det, _ = detector(threaded=True)
    feed_blocks(det, tone(1.0))
    t0 = time.monotonic()
    while det.features()["voice_on"] != 1.0 and time.monotonic() - t0 < 5.0:
        time.sleep(0.01)
    try:
        assert det.features()["voice_on"] == 1.0 and det.features()["voice_start_n"] == 1.0
        assert det._thread.name == "stage-voice" and det._thread.daemon
    finally:
        det.close()
    assert det._thread is None


# ------------------------------------------------------------------------------------------ Analyzer and drivers
def test_analyzer_without_a_detector_reports_zero_voice():
    an = Analyzer()
    an.feed(tone(0.2))
    f = an.features()
    assert all(f[k] == 0.0 for k in VOICE_KEYS)


def test_analyzer_hands_blocks_to_the_detector_and_reports_its_features():
    now = FakeNow()
    det, _ = detector(now=now)
    an = Analyzer(now=now, voice=det)
    x = np.stack([tone(1.0), tone(1.0)], axis=1).astype(np.float32)          # stereo, as the capture delivers it
    for i in range(0, len(x) - 512, 512):
        an.feed(x[i:i + 512])
        now.t += 512 / SR
    f = an.features()
    assert f["voice_on"] == 1.0 and f["voice"] > 0.9 and f["voice_start_n"] == 1.0
    assert all(isinstance(f[k], float) for k in VOICE_KEYS)
    now.t += 3.0                                                               # the input went away: silence, no voice
    f = an.features()
    assert f["silence"] == 1.0 and f["voice"] == 0.0 and f["voice_on"] == 0.0 and f["voice_start_n"] == 1.0


def test_a_detector_that_raises_never_disturbs_the_analysis():
    class Broken:
        def push(self, x, sr):
            raise RuntimeError("no")

        def features(self):
            raise RuntimeError("no")
    an = Analyzer(voice=Broken())
    an.feed(tone(0.2))
    f = an.features()
    assert f["level"] > 0.0 and f["voice"] == 0.0


def test_a_control_can_follow_the_voice_and_jump_when_singing_starts():
    spec = validate(dict(kind="audio", source="voice", attack_ms=0, release_ms=0))
    d = DriverRuntime(spec)
    assert d.step(1 / 60, {"voice": 0.8}) == pytest.approx(0.8) and d.step(1 / 60, {}) == 0.0
    t = DriverRuntime(validate(dict(kind="trigger", source="voice_start", decay_ms=200)))
    assert t.step(1 / 60, {"voice_start": 0.0, "voice_start_n": 0.0}) == 0.0
    assert t.step(1 / 60, {"voice_start": 0.0, "voice_start_n": 1.0}) == 1.0   # the counter, not the meter pulse
    assert 0.0 < t.step(1 / 60, {"voice_start": 0.0, "voice_start_n": 1.0}) < 1.0


# -------------------------------------------------------------------------------------- the real model (optional)
def formant_voice(sr=16000, seconds=2.5, f0=140.0, seed=0):
    """A sung-vowel-like sound made from scratch: a glottal pulse train with vibrato through three moving formant
    resonators, with syllable-rate loudness. Nothing recorded."""
    rng = np.random.default_rng(seed)
    n = int(sr * seconds)
    t = np.arange(n) / sr
    f = f0 * (1 + 0.03 * np.sin(2 * np.pi * 5.5 * t) + 0.01 * np.cumsum(rng.standard_normal(n)) / np.sqrt(sr))
    ph = np.cumsum(f) / sr
    src = np.diff(np.concatenate(([0.0], (ph % 1.0) ** 2))) + 0.02 * rng.standard_normal(n)
    vowels = [(730, 1090, 2440), (270, 2290, 3010), (300, 870, 2240), (530, 1840, 2480), (570, 840, 2410)]
    seg, k = int(0.28 * sr), int(0.04 * sr)
    out = np.zeros(n)
    for j, bw in enumerate((80.0, 100.0, 140.0)):
        fj = np.concatenate([np.full(seg, vowels[(i // seg) % len(vowels)][j], dtype=float) for i in range(0, n, seg)])[:n]
        fj = np.convolve(fj, np.ones(k) / k, mode="same")
        r = math.exp(-math.pi * bw / sr)
        c = (2 * r * np.cos(2 * np.pi * fj / sr)).tolist()
        y1 = y2 = 0.0
        y = [0.0] * n
        s = src.tolist()
        for i in range(n):
            v = s[i] + c[i] * y1 - r * r * y2
            y2, y1 = y1, v
            y[i] = v
        out += np.asarray(y)
    out *= np.clip(0.55 + 0.45 * np.sin(2 * np.pi * 3.5 * t - 1.0), 0, 1)
    return (0.5 * out / np.abs(out).max()).astype(np.float32)


def drums(sr=16000, seconds=2.5, seed=1):
    rng = np.random.default_rng(seed)
    n = int(sr * seconds)
    d = np.zeros(n)
    for b in range(0, n - sr // 2, sr // 2):
        k = np.arange(int(0.15 * sr))
        d[b:b + k.size] += np.sin(2 * np.pi * (50 + 90 * np.exp(-k / 300)) * k / sr) * np.exp(-k / 900)
        m = int(0.1 * sr)
        d[b + sr // 4:b + sr // 4 + m] += 0.5 * rng.standard_normal(m) * np.exp(-np.arange(m) / 350)
    return 0.6 * d


def pink(n, seed=2):
    w = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    w[1:] /= np.sqrt(np.arange(1, w.size))
    x = np.fft.irfft(w, n)
    return 0.3 * x / np.abs(x).max()


@pytest.fixture(scope="module")
def real_model():
    pytest.importorskip("onnxruntime")
    if vo.find_silero_model() is None:
        pytest.skip("the Silero VAD model file is not installed (pip install silero-vad)")
    return vo.SileroOnnx()


@pytest.mark.parametrize("name", ["silence", "white noise", "pink noise", "tone", "drums"])
def test_real_model_does_not_call_these_a_voice(real_model, name):
    n = int(2.5 * 16000)
    x = {"silence": np.zeros(n), "white noise": 0.3 * np.random.default_rng(0).standard_normal(n), "pink noise": pink(n),
         "tone": tone(2.5, 440.0, 0.5, 16000), "drums": drums()}[name]
    real_model.reset()
    det = vo.VoiceDetector(model_factory=lambda: real_model, threaded=False)
    peak = [0.0]
    det.listeners.append(lambda chunk, on: peak.__setitem__(0, max(peak[0], det.smoother.value)))
    feed_blocks(det, x, sr=16000)
    f = det.features()
    assert det.chunks > 70 and f["voice_on"] == 0.0 and f["voice_start_n"] == 0.0 and peak[0] < 0.3, (name, peak[0])


def test_real_model_hears_a_synthetic_sung_voice_through_the_48k_path(real_model):
    v16 = formant_voice()
    x = np.repeat(v16, 3).astype(np.float64)                     # 48 kHz, as the capture delivers it
    x = np.convolve(x, np.ones(3) / 3, mode="same")
    now = FakeNow()
    real_model.reset()
    det = vo.VoiceDetector(model_factory=lambda: real_model, threaded=False, now=now)
    an = Analyzer(now=now, voice=det)
    on = []
    for i in range(0, len(x) - 512, 512):
        an.feed(x[i:i + 512])
        now.t += 512 / SR
        on.append(an.features()["voice_on"])
    f = an.features()
    assert np.mean(on[len(on) // 4:]) > 0.8, np.mean(on)         # the gate is open for nearly all of the phrase
    assert f["voice_start_n"] == 1.0 and det.status()["state"] == "ready"
    assert det.last_ms < 50.0


# -------------------------------------------------------------------------------------------------------- lyrics
def chunks(seconds, value=0.1):
    return [np.full(vo.CHUNK, value, dtype=np.float32) for _ in range(int(seconds * 16000 / vo.CHUNK))]


def listener(**kw):
    heard = []

    def transcribe(audio):
        heard.append(audio)
        return f"  line {len(heard)}\n with\tspaces "
    kw.setdefault("threaded", False)
    kw.setdefault("enabled", True)
    return ly.LyricsListener(transcriber=transcribe, **kw), heard


def say(L, seconds, on, value=0.1):
    for c in chunks(seconds, value):
        L.feed(c, on)


def test_lyrics_are_off_by_default_and_then_keep_no_audio_at_all():
    L = ly.LyricsListener(transcriber=lambda a: "x", threaded=False)
    assert L.enabled is False
    say(L, 1.0, True)
    say(L, 1.0, False)
    assert L._parts == [] and len(L._lead) == 0 and L.phrases == 0
    assert L.packet() == dict(on=False, status="off", detail="", lines=[])


def test_a_finished_phrase_is_transcribed_with_a_short_lead_in_and_only_voiced_audio_is_kept():
    L, heard = listener()
    say(L, 3.0, False, value=0.7)                                # a long stretch with no voice: only the lead-in survives
    assert L._lead_len <= int(0.3 * 16000) + vo.CHUNK and L._parts == []
    say(L, 2.0, True, value=0.1)
    assert heard == []                                           # still singing: nothing is sent yet
    say(L, 1.0, False, value=0.0)
    assert len(heard) == 1 and heard[0].dtype == np.float32
    n = heard[0].size / 16000
    assert 2.0 + 0.5 <= n <= 2.0 + 0.3 + 0.6 + 0.1              # voice + lead-in + the closing gap, not the 3 s before
    assert float(np.mean(heard[0] == np.float32(0.1))) > 0.6
    assert L.lines() == ["line 1 with spaces"] and L._parts == []
    p = L.packet()
    assert p["on"] is True and p["status"] == "listening" and p["lines"] == ["line 1 with spaces"]


def test_short_noises_are_ignored_and_a_long_phrase_is_cut():
    L, heard = listener(max_phrase=4.0)
    say(L, 0.2, True)
    say(L, 1.0, False)
    assert heard == []
    say(L, 9.0, True)
    assert len(heard) == 2 and all(h.size <= 4.0 * 16000 + vo.CHUNK for h in heard)


def test_only_the_last_few_lines_are_kept_and_switching_off_forgets_them():
    L, heard = listener(keep=3)
    for _ in range(5):
        say(L, 1.0, True)
        say(L, 1.0, False)
    assert L.lines() == ["line 3 with spaces", "line 4 with spaces", "line 5 with spaces"]
    say(L, 1.0, True)
    L.set_enabled(False)
    assert L.lines() == [] and L._parts == [] and L.packet()["lines"] == [] and L.packet()["status"] == "off"
    say(L, 1.0, True)
    say(L, 1.0, False)
    assert len(heard) == 5


def test_a_missing_speech_package_says_what_to_install_and_a_bad_phrase_is_skipped():
    def missing():
        raise ImportError("No module named 'faster_whisper'")
    L = ly.LyricsListener(enabled=True, threaded=False, transcriber_factory=missing)
    say(L, 1.0, True)
    say(L, 1.0, False)
    p = L.packet()
    assert p["status"] == "unavailable" and "pip install faster-whisper" in p["detail"] and p["lines"] == []
    say(L, 1.0, True)
    assert L._parts == []                                        # nothing is buffered once it is known to be unavailable
    n = [0]

    def flaky(audio):
        n[0] += 1
        if n[0] == 1:
            raise RuntimeError("bad audio")
        return "second"
    L2 = ly.LyricsListener(transcriber=flaky, enabled=True, threaded=False)
    for _ in range(2):
        say(L2, 1.0, True)
        say(L2, 1.0, False)
    assert L2.lines() == ["second"] and L2.packet()["status"] == "listening"


def test_text_is_cleaned_and_cut():
    assert ly.clean_line("  a\x00b\n\tc  ") == "a b c"
    assert ly.clean_line(None) == "" and ly.clean_line(5) == ""
    assert len(ly.clean_line("word " * 200)) <= ly.MAX_LINE


def test_the_voice_worker_never_waits_for_the_transcriber_and_old_phrases_are_replaced():
    gate, started = threading.Event(), threading.Event()

    def slow(audio):
        started.set()
        gate.wait(5.0)
        return "late"
    L = ly.LyricsListener(transcriber=slow, enabled=True, threaded=True)
    t0 = time.perf_counter()
    for _ in range(5):
        say(L, 1.0, True)
        say(L, 1.0, False)
        started.wait(2.0)
    took = time.perf_counter() - t0
    try:
        assert took < 1.0 and len(L._jobs) <= 2 and L.dropped >= 2
    finally:
        gate.set()
        L.close()


def test_lyrics_ride_on_the_voice_detector_and_tests_load_no_speech_model():
    det, _ = detector()
    L, heard = listener()
    det.listeners.append(L.feed)
    feed_blocks(det, tone(2.0))
    feed_blocks(det, np.zeros(2 * SR))
    assert len(heard) == 1 and 1.5 < heard[0].size / 16000 < 3.5
    assert "faster_whisper" not in sys.modules
