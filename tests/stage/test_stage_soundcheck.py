"""Tests for stage.tools.soundcheck. Synthetic signals only; no audio device is opened and no audio is stored."""
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from stage.tools import soundcheck as sc  # noqa: E402

SR = 48000
STEPS = {   # 16 steps per bar: kick, snare, hat positions
    "four": {"K": [0, 4, 8, 12], "S": [4, 12], "H": [2, 6, 10, 14]},
    "break": {"K": [0, 6, 10], "S": [4, 12], "H": [0, 2, 6, 8, 10, 14]},
    "half": {"K": [0, 10], "S": [8], "H": [0, 2, 4, 6, 10, 12, 14]},
}


def _hp_noise(rng, n, f_lo, f_hi=None):
    x = rng.standard_normal(n)
    f = np.fft.rfft(x)
    fr = np.fft.rfftfreq(n, 1 / SR)
    f[fr < f_lo] = 0
    if f_hi:
        f[fr > f_hi] = 0
    y = np.fft.irfft(f, n)
    return y / np.sqrt(np.mean(y ** 2))


def drum_kick(rng):
    t = np.arange(int(0.3 * SR)) / SR
    ph = 2 * np.pi * np.cumsum(45 + 110 * np.exp(-t / 0.03)) / SR
    env = np.minimum(t / 0.002, 1.0) * np.exp(-t / 0.08)
    click = _hp_noise(rng, t.size, 200, 2500) * np.exp(-t / 0.004) * 0.08
    return (0.9 * env * np.sin(ph) + click).astype(np.float32)


def drum_snare(rng):
    t = np.arange(int(0.25 * SR)) / SR
    noise = _hp_noise(rng, t.size, 500, 12000) * np.exp(-t / 0.07) * 0.22
    body = np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05) * 0.3
    return (noise + body).astype(np.float32)


def drum_hat(rng):
    t = np.arange(int(0.08 * SR)) / SR
    return (_hp_noise(rng, t.size, 7000) * np.exp(-t / 0.015) * 0.09).astype(np.float32)


def synth_pattern(bpm, style, seconds=14.0, seed=0, gap=None, extras=True, lead=0.4):
    """Drum pattern with bass line and pad (sidechain-pumped by the kick). Returns (signal, truth dict)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    x = np.zeros(n)
    step = 60.0 / bpm / 4.0
    bar = step * 16
    pat = STEPS[style]
    truth = {"kick": [], "snare": [], "hat": []}
    shots = {"kick": drum_kick(rng), "snare": drum_snare(rng), "hat": drum_hat(rng)}
    key = {"K": "kick", "S": "snare", "H": "hat"}
    nbar = int((seconds - lead) / bar) + 1
    for b in range(nbar):
        for k, name in key.items():
            for s in pat[k]:
                t = lead + b * bar + s * step
                if t > seconds - 0.4 or (gap and gap[0] <= t < gap[1]):
                    continue
                i = int(round(t * SR))
                shot = shots[name] * (0.9 + 0.2 * rng.random())
                m = min(shot.size, n - i)
                x[i:i + m] += shot[:m]
                truth[name].append(t)
    if extras:
        tt = np.arange(n) / SR
        duck = np.ones(n)
        for t in truth["kick"]:
            i = int(round(t * SR))
            m = min(int(0.4 * SR), n - i)
            duck[i:i + m] = np.minimum(duck[i:i + m], 1.0 - 0.85 * np.exp(-np.arange(m) / SR / 0.12))
        pad = sum(np.sin(2 * np.pi * f * tt + p) for f, p in ((220.0, 0.1), (277.2, 0.7), (329.6, 1.3), (440.0, 2.1)))
        x += 0.04 * pad * duck
        bass = np.zeros(n)
        for b in range(nbar):
            for s in range(16):
                if s % 4 != 2:
                    continue
                t0 = lead + b * bar + s * step
                i, ln = int(t0 * SR), int(step * 3.6 * SR)
                if i >= n:
                    continue
                m = min(ln, n - i)
                env = np.minimum(np.arange(m) / (0.008 * SR), 1.0) * np.minimum((m - np.arange(m)) / (0.01 * SR), 1.0)
                f0 = (55.0, 55.0, 49.0, 41.2)[b % 4]
                bass[i:i + m] += env * np.sin(2 * np.pi * f0 * np.arange(m) / SR)
        x += 0.28 * bass * duck
    x = x / max(1.0, np.abs(x).max() / 0.9)
    return x.astype(np.float32), {k: np.array(v) for k, v in truth.items()}


def fmeasure(ref, est, tol=0.05):
    pairs = sc.match_onsets(ref, est, tol)
    tp = len(pairs)
    p = tp / len(est) if len(est) else 0.0
    r = tp / len(ref) if len(ref) else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0, p, r


COMBOS = [(100, "four"), (100, "break"), (100, "half"), (128, "four"), (128, "break"), (128, "half"),
          (174, "four"), (174, "break"), (174, "half")]


@pytest.mark.parametrize("bpm,style", COMBOS)
def test_reference_analysis_on_drum_patterns(bpm, style):
    x, truth = synth_pattern(bpm, style)
    ref = sc.analyze_reference(x, SR)
    assert ref.tempo_bpm is not None
    assert abs(ref.tempo_bpm - bpm) <= 1.0, (ref.tempo_bpm, ref.tempo_candidates)
    # 2026-12-06: the reference is now a trained classifier validated on annotated recordings (stage.tools.drumeval:
    # F about 0.8 to 0.93 on real mixes, where the old hand-tuned reference scored 0.1 to 0.5 although it passed
    # F > 0.9 here). On this generator it makes two known confusions: the sine bass notes with a sharp attack read
    # as extra kicks in the half-time pattern, and an extra hat on the snares (whose noise reaches 12 kHz).
    floor = {"kick": 0.65, "snare": 0.9, "hat": 0.65}
    from stage.audio import Analyzer
    an, live, last = Analyzer(sample_rate=SR, now=lambda: 0.0), {c: [] for c in sc.CLASSES}, {c: 0 for c in sc.CLASSES}
    for i in range(0, len(x), 512):
        an.feed(x[i:i + 512])
        for c in sc.CLASSES:
            k = an.onset_count(c)
            live[c] += [(i + 512) / SR] * (k - last[c])
            last[c] = k
    fr, fl = [], []
    for c in sc.CLASSES:
        f, p, r = fmeasure(truth[c], ref.onsets[c])
        assert f > floor[c], (c, f, p, r)
        fr.append(f)
        fl.append(fmeasure(truth[c], live[c])[0])
    assert np.mean(fr) >= np.mean(fl), (fr, fl)       # hindsight and no latency: the reference beats the live detector
    # onset times are accurate, not just inside the window
    pairs = sc.match_onsets(truth["kick"], ref.onsets["kick"], 0.05)
    err = np.array([ref.onsets["kick"][j] - truth["kick"][i] for i, j in pairs])
    assert abs(np.median(err)) < 0.015


def test_reference_beat_grid_follows_the_tempo():
    x, truth = synth_pattern(128, "four")
    ref = sc.analyze_reference(x, SR)
    iv = np.diff(ref.beats)
    assert len(ref.beats) > 15
    assert abs(np.median(iv) - 60.0 / 128) < 0.004


def test_reference_on_silence_and_noise_is_quiet():
    ref = sc.analyze_reference(np.zeros(SR * 6, dtype=np.float32), SR)
    assert ref.tempo_bpm is None and all(len(ref.onsets[c]) == 0 for c in sc.CLASSES)
    rng = np.random.default_rng(3)
    ref = sc.analyze_reference((0.2 * rng.standard_normal(SR * 8)).astype(np.float32), SR)
    assert sum(len(ref.onsets[c]) for c in sc.CLASSES) < 6


# ---- scoring ------------------------------------------------------------------------------------------

def test_match_onsets_is_one_to_one():
    assert sc.match_onsets([1.0, 2.0], [1.01, 1.02, 2.2]) == [(0, 0)]
    assert sc.match_onsets([1.0], [1.04]) == [(0, 0)]
    assert sc.match_onsets([1.0], [1.06]) == []


def test_score_exact_shifted_missing_extra():
    ref = np.arange(2.0, 12.0, 0.5)
    s = sc.score_class(ref, ref.copy(), duration=14.0, window=(0.0, 14.0))
    assert s["f"] == 1.0 and s["latency_median_s"] == 0.0
    s = sc.score_class(ref, ref + 0.03, duration=14.0, window=(0.0, 14.0))
    assert s["f"] == 1.0 and abs(s["latency_median_s"] - 0.03) < 1e-6 and abs(s["latency_p90_s"] - 0.03) < 1e-6
    s = sc.score_class(ref, ref + 0.2, duration=14.0, window=(0.0, 14.0))
    assert s["f"] == 0.0
    assert abs(s["best_lag_s"] - 0.2) < 0.011 and s["f_at_best_lag"] > 0.9
    s = sc.score_class(ref, ref[::2], duration=14.0, window=(0.0, 14.0))
    assert s["precision"] == 1.0 and s["recall"] == 0.5 and abs(s["f"] - 2 / 3) < 1e-3
    s = sc.score_class(ref, np.concatenate([ref, ref + 0.25]), duration=14.0, window=(0.0, 14.0))
    assert s["recall"] == 1.0 and s["precision"] == 0.5
    s = sc.score_class([], [], duration=5.0, window=(0.0, 5.0))
    assert s["f"] is None and s["n_ref"] == 0


def test_false_onsets_per_minute_in_quiet_sections():
    ref = np.concatenate([np.arange(1.0, 5.0, 0.5), np.arange(25.0, 29.0, 0.5)])
    live = np.concatenate([ref, [10.0, 12.0, 14.0, 16.0, 18.0, 20.0]])    # 6 false onsets inside the long gap
    q = sc.quiet_regions(ref, 30.0)
    assert any(abs(a - 4.8) < 0.1 and abs(b - 24.7) < 0.1 for a, b in q)
    s = sc.score_class(ref, live, duration=30.0, quiet=q, window=(0.0, 30.0))
    span = sum(b - a for a, b in q)
    assert abs(s["false_per_min"] - 6 / span * 60.0) < 0.1


def test_band_stats_flags_clipped_and_stuck():
    n = 600
    stats = sc.band_stats({"a": np.ones(n), "b": np.zeros(n), "c": np.linspace(0, 1, n)})
    assert "clipped" in stats["a"]["flags"] and stats["a"]["range_used"] == 0.0
    assert "stuck_low" in stats["b"]["flags"]
    assert stats["c"]["flags"] == [] and stats["c"]["range_used"] > 0.8


def test_grid_is_bounded_and_uses_real_constructor_parameters():
    import inspect
    from stage.audio import Analyzer
    grid = sc.default_grid()
    assert 2 <= len(grid) <= sc.MAX_SETS and grid[0] == ("default", {})
    names = [g[0] for g in grid]
    assert len(set(names)) == len(names)
    allowed = set(inspect.signature(Analyzer.__init__).parameters)
    for _, params in grid:
        assert set(params) <= allowed
        Analyzer(**params)


# ---- live run with a fake capture ----------------------------------------------------------------------

def fake_capture_for(x, stereo=True, block=512):
    def capture(device, stop, feed, sample_rate):
        for i in range(0, len(x), block):
            if stop.is_set():
                return
            b = x[i:i + block]
            feed(np.stack([b, b], axis=1) if stereo else b)
        stop.wait()
    return capture


def silent_capture(device, stop, feed, sample_rate):
    stop.wait()


def run(argv, capture):
    lines = []
    code = sc.main(argv, capture=capture, say=lines.append)
    return code, "\n".join(map(str, lines))


@pytest.fixture(scope="module")
def pattern():
    return synth_pattern(128, "four", seconds=16.0, gap=(8.0, 12.0))


def test_listen_scores_the_live_detector_and_writes_numbers_only(tmp_path, pattern):
    x, truth = pattern
    out = tmp_path / "sc"
    code, text = run(["listen", "--seconds", "16", "--label", "My Track!", "--out", str(out)], fake_capture_for(x))
    assert code == 0, text
    j = json.loads((out / "My_Track.json").read_text())
    assert (out / "My_Track.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert abs(j["reference"]["tempo_bpm"] - 128) < 1.0
    for c in sc.CLASSES:
        s = j["scores"][c]
        assert s["n_ref"] > 0 and s["n_live"] >= 0
        for key in ("precision", "recall", "f", "latency_median_s", "latency_p90_s", "false_per_min"):
            assert key in s
    assert j["scores"]["kick"]["f"] > 0.5            # the live kick detector works on this clean pattern
    assert j["scores"]["kick"]["latency_median_s"] is not None
    assert set(j["band_stats"]) >= {"low", "mid", "high"}
    assert len(j["live"]["bands"]["series"]["low"]) >= 16 * 30 - 2
    assert "kick" in text and "BPM" in text and "no audio was stored" in text


def test_sweep_runs_all_sets_and_reports_best(tmp_path, pattern):
    x, _ = pattern
    grid = [("default", {}), ("kick_sensitive", {"kick_threshold": 0.3}),
            ("sh_strict", {"snare_threshold": 0.8, "hat_threshold": 0.8})]
    args = sc.build_parser().parse_args(["listen", "--seconds", "16", "--label", "sw", "--out", str(tmp_path),
                                         "--sweep"])
    args.grid = grid
    lines = []
    code = sc.run_listen(args, capture=fake_capture_for(x), say=lines.append)
    assert code == 0
    j = json.loads((tmp_path / "sw.json").read_text())
    names = [s["name"] for s in j["sweep"]["sets"]]
    assert names == ["default", "kick_sensitive", "sh_strict"]
    assert j["sweep"]["sets"][0]["scores"] == j["scores"]
    for s in j["sweep"]["sets"][1:]:
        assert s["cpu_fraction"] > 0
    best = j["sweep"]["best"]
    assert set(best) == {"kick", "snare", "hat", "overall"}
    for c in best.values():
        assert c["gain"] >= -1e-9 and c["name"] in names
    assert any("best overall" in str(line) for line in lines)


def test_report_merges_tracks(tmp_path, pattern):
    x, _ = pattern
    grid = [("default", {}), ("loose", {"hat_threshold": 0.3})]
    for label, seed in (("a", 1), ("b", 2)):
        xx, _ = synth_pattern(128, "four", seconds=16.0, seed=seed, gap=(8.0, 12.0))
        args = sc.build_parser().parse_args(["listen", "--seconds", "16", "--label", label, "--out", str(tmp_path),
                                             "--sweep"])
        args.grid = grid
        assert sc.run_listen(args, capture=fake_capture_for(xx), say=lambda m: None) == 0
    code, text = run(["report", str(tmp_path / "*.json"), "--json", str(tmp_path / "merged.out")], None)
    assert code == 0 and "default" in text and "loose" in text
    merged = json.loads((tmp_path / "merged.out").read_text())
    row = next(r for r in merged["sets"] if r["name"] == "default")
    assert row["tracks"] == 2 and row["overall"]["worst"] <= row["overall"]["mean"]
    code, text = run(["report", str(tmp_path / "nothing*.json")], None)
    assert code != 0


# ---- the copyright guarantee ----------------------------------------------------------------------------

def test_no_audio_is_written_anywhere(tmp_path, monkeypatch, pattern):
    x, _ = pattern
    import tempfile
    import wave

    def boom(*a, **k):
        raise AssertionError("the harness must not create temp files or audio files")
    for name in ("mkstemp", "mkdtemp", "NamedTemporaryFile", "TemporaryFile", "SpooledTemporaryFile"):
        monkeypatch.setattr(tempfile, name, boom)
    for name in ("save", "savez", "savez_compressed", "savetxt"):
        monkeypatch.setattr(np, name, boom)
    monkeypatch.setattr(wave, "open", boom)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    args = sc.build_parser().parse_args(["listen", "--seconds", "16", "--label", "t", "--out", str(out), "--sweep"])
    args.grid = [("default", {}), ("x", {"kick_threshold": 0.4})]
    assert sc.run_listen(args, capture=fake_capture_for(x), say=lambda m: None) == 0
    files = sorted(p for p in tmp_path.rglob("*") if p.is_file())
    assert {p.suffix for p in files} <= {".json", ".png"}, files
    assert [p.name for p in files if p.suffix == ".json"] == ["t.json"]
    # no file holds raw samples: look for runs of the captured float32 / int16 / float64 bytes in every file
    mono = x.astype(np.float32)
    probes = []
    for start in (SR, 3 * SR, 6 * SR):
        w = mono[start:start + 64]
        probes += [w.tobytes(), (w * 32767).astype(np.int16).tobytes(), w.astype(np.float64).tobytes()]
    for p in files:
        data = p.read_bytes()
        for pr in probes:
            assert pr[:128] not in data
        if p.suffix == ".png":
            assert len(data) < 300_000
    # the JSON holds only numbers, short strings and bounded lists (band envelopes at 30 Hz, onset times)
    j = json.loads((out / "t.json").read_text())
    limit = int(16 * sc.BAND_RATE) + 5

    def walk(v, key=""):
        if isinstance(v, dict):
            for k, vv in v.items():
                assert "sample" not in k.lower() or k == "samples" or k == "sample_rate"
                walk(vv, k)
        elif isinstance(v, list):
            assert len(v) <= limit, (key, len(v))
            for vv in v:
                walk(vv, key)
        else:
            assert v is None or isinstance(v, (int, float, bool)) or (isinstance(v, str) and len(v) < 80), (key, v)
    walk(j)
    assert j["capture"]["samples"] == len(x)


def test_module_source_has_no_audio_file_facilities():
    src = Path(sc.__file__).read_text(encoding="utf-8")
    body = src.split('"""', 2)[2]
    for bad in ("import wave", "import tempfile", "soundfile", "np.save", "numpy.save", ".tofile(", "scipy.io"):
        assert bad not in body, bad
    assert "never written to disk" in src.lower().replace("\n", " ") or "NEVER written to disk" in src


# ---- silence --------------------------------------------------------------------------------------------

def test_silent_capture_exits_nonzero_with_a_clear_message(tmp_path):
    code, text = run(["listen", "--seconds", "5", "--label", "s", "--out", str(tmp_path), "--start-timeout", "0.4"],
                     silent_capture)
    assert code != 0
    assert "stayed silent" in text
    assert list(tmp_path.iterdir()) == []


def test_zero_valued_capture_is_silent_too(tmp_path):
    z = np.zeros(SR * 6, dtype=np.float32)
    code, text = run(["listen", "--seconds", "5", "--label", "s", "--out", str(tmp_path)], fake_capture_for(z))
    assert code != 0 and "stayed silent" in text


def test_devices_command_lists_without_crashing(monkeypatch):
    import stage.audio as audio
    monkeypatch.setattr(audio, "list_devices", lambda sc=None: ["Speakers (Test)"])
    code, text = run(["devices"], None)
    assert code == 0 and "Speakers (Test)" in text
