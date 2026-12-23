"""stage.offline_audio: the audio-driven offline render (a soundtrack analysed by Stage's own Analyzer in frame time).

GL is faked (the plan is the picture). One test muxes with a real ffmpeg and is skipped without one."""
import json
import math
import shutil
import subprocess
import wave

import numpy as np
import pytest

from stage import audio as sa
from stage import offline as off
from stage import offline_audio as oa
from stage.engine import Engine

SR = 48000


# ------------------------------------------------------------------------------------------------ synthetic audio
def kick(dur=0.12):
    t = np.arange(int(dur * SR)) / SR
    env = np.minimum(t / 0.004, 1.0) * np.exp(-t / 0.035)
    return (0.8 * env * np.sin(2 * np.pi * 60 * t)).astype(np.float32)


def click_track(seconds, bpm=120.0, first=0.5, stereo=True):
    """Kicks on every beat from `first` on (a synthetic click track)."""
    x = np.zeros(int(seconds * SR), np.float32)
    k = kick()
    t = first
    while t < seconds:
        i = int(round(t * SR))
        n = min(len(k), len(x) - i)
        x[i:i + n] += k[:n]
        t += 60.0 / bpm
    return np.stack([x, x], axis=1) if stereo else x


def kick_times(seconds, bpm=120.0, first=0.5):
    out, t = [], first
    while t < seconds:
        out.append(t)
        t += 60.0 / bpm
    return out


# ------------------------------------------------------------------------------------------------ fakes
class PlanRenderer:
    """Fake GL: records what every frame's plan draws and its composition effects."""

    def __init__(self, clock):
        self.clock, self.calls, self.limits = clock, [], []

    def __call__(self, plan, dt):
        draws = tuple(d.get("clip_id") for layer in plan.get("layers") or () for d in layer.get("draws") or ())
        self.calls.append(dict(t=self.clock(), beat=float(plan.get("beat", 0.0)), draws=draws,
                               fx=[(e["type"], dict(e["values"])) for e in plan.get("comp_fx") or ()]))
        return np.zeros((2, 4, 3), np.uint8)

    def close(self):
        pass


class ListSink:
    def __init__(self):
        self.frames = []

    def write(self, f):
        self.frames.append(f)

    def close(self):
        pass


class FakeAsk:
    """A constrained model that always answers the first name it is offered."""

    def __init__(self):
        self.calls = 0

    def __call__(self, prompt, strict=False, choices=None):
        self.calls += 1
        if choices:
            return dict(answer=choices[0], raw=choices[0], constrained=True)
        return "1"


# ------------------------------------------------------------------------------------------------ the feed
def test_every_frame_gets_exactly_what_a_live_capture_would_have_given_the_analyser(tmp_path):
    """The live path: LoopbackSource hands 512-sample blocks to an Analyzer as they arrive (each at the time its last
    sample was captured) and the render loop reads features() at frame time. The offline feed must give the engine
    the same numbers on every frame."""
    fps, seconds = 24, 3.0
    x = click_track(seconds)
    clock = off.FixedStepClock(fps)
    start_frame = 5
    start = clock.t0 + start_frame / fps
    feed = oa.FileAudio(x, SR, start, clock)
    an = sa.Analyzer(sample_rate=SR, now=feed.now)
    eng = Engine(tmp_path, tmp_path / "state", analyzer=an, now=clock)
    got = []
    try:
        for f in range(start_frame + int(seconds * fps)):
            feed.advance(an)
            eng.frame(clock.dt)
            if f >= start_frame:
                got.append({k: eng._last_signals[k] for k in sa.FEATURE_KEYS})
            clock.step()
    finally:
        eng.close()

    # the live path, through LoopbackSource's own capture hand-off
    t = [off.T0]
    live = sa.Analyzer(sample_rate=SR, now=lambda: t[0])
    want = []

    def capture(device, stop, feed_fn, sample_rate):
        pos, block = 0, 512
        for f in range(int(seconds * fps)):
            ft = off.T0 + (start_frame + f) / fps        # frame time, written as the offline clock writes it
            while pos + block <= len(x) and start + (pos + block) / SR <= ft + 1e-12:
                t[0] = start + (pos + block) / SR            # the block arrives when its last sample is captured
                feed_fn(x[pos:pos + block])
                pos += block
            t[0] = ft
            want.append(live.features())
        stop.set()

    src = sa.LoopbackSource(live, capture=capture, wait=lambda stop, s: True, tap_clock=lambda: t[0])
    src._run()
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert a == b


def test_a_kick_reaches_the_engine_on_its_own_frame_or_the_next():
    fps, seconds = 24, 4.0
    x = click_track(seconds)
    clock = off.FixedStepClock(fps)
    feed = oa.FileAudio(x, SR, clock(), clock)
    an = sa.Analyzer(sample_rate=SR, now=feed.now)
    rises, last = [], 0.0
    for f in range(int(seconds * fps)):
        feed.advance(an)
        k = an.features()["kick_n"]
        if k > last:
            rises.append(f)
        last = k
        clock.step()
    want = [math.ceil(t * fps) for t in kick_times(seconds)]
    assert len(rises) == len(want)
    assert all(0 <= r - w <= 1 for r, w in zip(rises, want))


def test_the_feed_never_hands_over_samples_from_the_future():
    clock = off.FixedStepClock(30)
    x = np.zeros((SR, 2), np.float32)
    feed = oa.FileAudio(x, SR, clock() + 0.5, clock)
    fed = []

    class Rec:
        def feed(self, b):
            fed.append((feed.now(), len(b)))
    for _ in range(30):
        feed.advance(Rec())
        assert feed.pos / SR <= max(0.0, clock() - feed.start) + 1e-9
        clock.step()
    assert fed and all(n == 512 for _, n in fed)
    assert all(t <= clock() for t, _ in fed)


# ------------------------------------------------------------------------------------------------ tempo and phase
def test_tempo_and_downbeat_come_from_the_file():
    x = click_track(10.0, bpm=120.0, first=0.5)
    info = oa.analyse_file(x, SR)
    assert abs(info["tempo"] - 120.0) < 2.0
    assert abs(oa.estimate_downbeat(info["onsets"], 120.0) - 0.5) < 0.02


def test_the_grid_puts_beat_zero_on_the_downbeat():
    g = oa.BeatGrid(158.15, 0.39)
    assert g.time_of(0) == pytest.approx(0.39)
    assert g.time_of(4) == pytest.approx(0.39 + 4 * 60 / 158.15)
    assert g.beat_at(0.39) == pytest.approx(0.0)
    assert g.frame_of(0, 24) == math.ceil(0.39 * 24)


def test_loop_audio_beats_loops_musically_with_tiny_crossfades():
    bpm, beats = 120.0, 8
    src = (np.random.default_rng(1).standard_normal((int(4.1 * SR), 2)) * 0.1).astype(np.float32)
    y = oa.loop_audio(src, SR, bpm, beats, seconds=13.0)
    L = int(round(beats * 60 / bpm * SR))
    assert len(y) == int(round(13.0 * SR))
    xf = int(round(oa.LOOP_XFADE * SR))
    # past the crossfade, each copy is the source sample for sample
    for k in range(3):
        a = k * L
        np.testing.assert_array_equal(y[a + xf:a + L], src[xf:L])
    # at a seam the old loop's own continuation fades out under the new loop's head
    i = L + xf // 2
    assert np.allclose(y[i], src[xf // 2] * oa._fade_in(xf)[xf // 2] + src[L + xf // 2] * oa._fade_out(xf)[xf // 2],
                       atol=1e-6)


def test_loop_audio_refuses_a_loop_longer_than_the_file():
    with pytest.raises(off.OfflineError):
        oa.loop_audio(np.zeros((SR, 2), np.float32), SR, 120.0, 8, seconds=10.0)


# ------------------------------------------------------------------------------------------------ the hero schedule
def test_hero_opens_returns_every_n_bars_and_closes():
    g = oa.BeatGrid(120.0, 0.0)
    slots = oa.schedule(30 * 2.0, g, cut_bars=2, hero_every=4)             # 30 bars of 2 s
    bars = [s.bar for s in slots]
    assert bars == list(range(0, 30, 2))
    heroes = [s.bar for s in slots if s.hero]
    assert heroes[0] == 0 and heroes[-1] == bars[-1]
    assert heroes == [0, 4, 8, 12, 16, 20, 24, 28]


def test_the_last_slot_is_the_hero_even_off_the_n_bar_grid():
    g = oa.BeatGrid(120.0, 0.0)
    slots = oa.schedule(12 * 2.0, g, cut_bars=2, hero_every=4)
    assert [s.bar for s in slots if s.hero] == [0, 4, 8, 10]


def test_hero_every_must_be_a_whole_number_of_cuts():
    with pytest.raises(off.OfflineError):
        oa.schedule(20.0, oa.BeatGrid(120.0, 0.0), cut_bars=2, hero_every=3)


# ------------------------------------------------------------------------------------------------ the reactive preset
def test_the_music_video_preset_is_accepted_by_the_engine_and_drives_from_the_kick(tmp_path):
    eng = Engine(tmp_path, tmp_path / "state")
    try:
        for c in oa.reactive_preset("mv"):
            eng.submit(c)
        eng.frame(1 / 30)
        assert not eng._errors, list(eng._errors)
        types = [e.type for e in eng.comp.effects]
        assert types[:2] == ["zoom", "levels"]
        zoom = eng.comp.effects[0].bank.drivers("amount")
        assert zoom and zoom[0]["kind"] == "trigger" and zoom[0]["source"] == "kick"
    finally:
        eng.close()


def test_preset_bounds_are_safe():
    """The pulse stays gentle: at most about 10 % zoom and 15 % brightness, with no strobe or invert."""
    cmds = oa.reactive_preset("mv")
    adds = [c for c in cmds if c["cmd"] == "fx_add"]
    assert not {c["type"] for c in adds} & {"strobe", "invert"}
    span = {"zoom": 2.0, "levels": 2.0}
    for c in cmds:
        if c["cmd"] == "driver_add" and c["path"] in ("comp/fx/0/amount", "comp/fx/1/brightness"):
            kind = "zoom" if c["path"].endswith("amount") else "levels"
            assert c["spec"]["amount"] * span[kind] <= (0.14 if kind == "zoom" else 0.15)
    assert oa.reactive_preset("off") == []


# ------------------------------------------------------------------------------------------------ the whole drive
DRIVE_S = 16.0


def _drive(tmp_path, seconds=DRIVE_S, bpm=120.0, downbeat=0.5, fps=24, preset="mv"):
    lib = tmp_path / "lib"
    from tests.stage.test_stage_offline import make_clip
    names = ["hero-19b", "a-4b", "b-4b", "c-4b"]
    for n in names:
        make_clip(lib, n, beats=19 if n.startswith("hero") else 4)
    from stage.library import Library
    library = Library(lib)
    library.rescan()
    x = click_track(seconds, bpm=bpm, first=downbeat)
    clock = off.FixedStepClock(fps)
    grid = oa.BeatGrid(bpm, downbeat)
    mv = oa.MusicVideo(lib, tmp_path / "state", clock, x, SR, grid, library=library)
    rend = PlanRenderer(clock)
    sink = ListSink()
    try:
        res = mv.run(rend, sink, FakeAsk(), hero="hero-19b", clips=["a-4b", "b-4b", "c-4b"], extras=[],
                     seconds=seconds, cut_bars=1, hero_every=2, preset=preset, log=lambda line: None)
    finally:
        mv.close()
        library.close()
    ids = off.library_ids(Library(lib))
    return res, rend, sink, ids, grid, mv


def test_the_take_starts_on_the_hero_with_the_audio_at_frame_zero(tmp_path):
    res, rend, sink, ids, grid, mv = _drive(tmp_path)
    rec = [c for c in rend.calls if c["t"] >= mv.start - 1e-9]
    assert len(sink.frames) == res["frames"] == int(round(DRIVE_S * 24))
    assert rec[0]["t"] == pytest.approx(mv.start)
    assert ids["hero-19b"] in rec[0]["draws"]                      # on screen from the first frame


def test_engine_beat_zero_is_the_downbeat_and_bars_keep_their_phase_before_it(tmp_path):
    res, rend, sink, ids, grid, mv = _drive(tmp_path)
    rec = [c for c in rend.calls if c["t"] >= mv.start - 1e-9]
    fps = 24
    for f, c in enumerate(rec):
        a = f / fps                                                  # audio time of this frame
        if a >= grid.downbeat:
            assert c["beat"] == pytest.approx(grid.beat_at(a), abs=1e-6)
        elif a >= grid.downbeat - grid.period * 4 + 1e-9:            # the lead-in bar: phase already right
            assert (c["beat"] - grid.beat_at(a)) % 4 == pytest.approx(0.0, abs=1e-6) or \
                (c["beat"] - grid.beat_at(a)) % 4 == pytest.approx(4.0, abs=1e-6)


def test_cuts_land_on_the_grid_and_the_hero_recurs_on_schedule(tmp_path):
    res, rend, sink, ids, grid, mv = _drive(tmp_path)
    rec = [c for c in rend.calls if c["t"] >= mv.start - 1e-9]
    names = {v: k for k, v in ids.items()}
    shown = [names.get(c["draws"][0]) if c["draws"] else None for c in rec]
    changes = [f for f in range(1, len(shown)) if shown[f] != shown[f - 1]]
    want = {grid.frame_of(s.bar * 4, 24) for s in res["slots"]}
    assert changes and set(changes) <= want
    for s in res["slots"]:
        f = grid.frame_of(s.bar * 4, 24)
        if f < len(shown):
            assert (shown[f] == "hero-19b") == s.hero
    assert shown[-1] == "hero-19b"
    assert set(res["played"]) >= {"a-4b", "b-4b", "c-4b"}


def test_kicks_pulse_the_zoom_on_their_frame(tmp_path):
    res, rend, sink, ids, grid, mv = _drive(tmp_path)
    rec = [c for c in rend.calls if c["t"] >= mv.start - 1e-9]
    zoom = np.array([dict(c["fx"])["zoom"]["amount"] for c in rec])
    on = [math.ceil(t * 24) for t in kick_times(DRIVE_S)]
    on = [f for f in on if f + 1 < len(zoom)]
    peak = [max(zoom[f], zoom[f + 1]) for f in on]
    assert min(peak) > 0.05
    between = [zoom[f + 6] for f in on if f + 6 < len(zoom)]          # a quarter second later, mostly decayed
    assert max(between) < 0.5 * min(peak)


def test_the_flash_limiter_is_off_unless_asked_and_never_forced(tmp_path):
    res, rend, sink, ids, grid, mv = _drive(tmp_path)
    assert res["flash_limit_frames"] == 0


def test_per_frame_analysis_is_kept_for_the_report(tmp_path):
    res, rend, sink, ids, grid, mv = _drive(tmp_path)
    sig = res["signals"]
    assert len(sig) == res["frames"]
    assert sig[-1]["kick_n"] >= len(kick_times(DRIVE_S)) - 1


# ------------------------------------------------------------------------------------------------ the soundtrack
def test_mux_command_copies_the_video_and_adds_the_soundtrack():
    cmd = oa.mux_cmd("ffmpeg", "v.mp4", "a.wav", "out.mp4")
    s = " ".join(cmd)
    assert "-map 0:v:0" in s and "-map 1:a:0" in s and "-c:v copy" in s and cmd[-1] == "out.mp4"
    assert "-shortest" not in cmd and "-itsoffset" not in cmd


def test_wav_holds_exactly_the_frames_length(tmp_path):
    x = click_track(2.0)
    p = tmp_path / "a.wav"
    oa.write_wav(p, x, SR, frames=30, fps=24)
    with wave.open(str(p)) as w:
        assert w.getnframes() == int(round(30 / 24 * SR)) and w.getframerate() == SR and w.getnchannels() == 2


def _ffmpeg():
    from stage import recorder as rec
    return rec.find_ffmpeg()


@pytest.mark.skipif(not _ffmpeg(), reason="no ffmpeg")
def test_muxed_audio_is_sample_aligned_to_frame_zero(tmp_path):
    ffmpeg = _ffmpeg()
    fps, n = 24, 48
    v = tmp_path / "v.mp4"
    sink = off.FfmpegSink(ffmpeg, v, (64, 48), fps)
    for i in range(n):
        sink.write(np.full((48, 64, 3), 40 + i, np.uint8))
    sink.close()
    x = np.zeros((int(n / fps * SR), 2), np.float32)
    marks = [0.25, 1.0, 1.5]
    for t in marks:
        i = int(t * SR)
        x[i:i + 48] = 0.9
    a = tmp_path / "a.wav"
    oa.write_wav(a, x, SR, frames=n, fps=fps)
    out = tmp_path / "out.mp4"
    oa.mux(ffmpeg, v, a, out)
    raw = subprocess.run([ffmpeg, "-v", "error", "-i", str(out), "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.float32)
    found = []
    for t in marks:
        lo = int((t - 0.05) * SR)
        seg = np.abs(y[lo:lo + int(0.1 * SR)])
        found.append((lo + int(np.argmax(seg > 0.3))) / SR)
    for t, f in zip(marks, found):
        assert abs(f - t) < 0.002                                    # within 2 ms (one 24 fps frame is 42 ms)


# ------------------------------------------------------------------------------------------------ the command
def test_offline_takes_audio_options():
    o = off.parse_args(["--clips", "a", "--out", "x.mp4", "--audio", "song.wav", "--bpm", "158.15", "--downbeat", "0.39",
                        "--loop-audio-beats", "19", "--hero", "h", "--hero-every", "4", "--cut-bars", "2",
                        "--reactive", "mv"])
    assert o.audio == "song.wav" and o.bpm == 158.15 and o.downbeat == 0.39 and o.loop_audio_beats == 19
    assert o.hero == "h" and o.hero_every == 4 and o.cut_bars == 2 and o.reactive == "mv"
    assert off.parse_args(["--clips", "a", "--out", "x.mp4"]).flash_limit is False        # opt-in


def test_offline_still_refuses_sound_capture_but_not_a_soundtrack(tmp_path, capsys):
    assert off.main(["--clips", "a", "--out", str(tmp_path / "x.mp4"), "--with-audio"]) == 2
    assert "--audio FILE" in capsys.readouterr().err


def test_hero_options_need_a_soundtrack(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(off, "live_stage", lambda state: None)
    assert off.main(["--clips", "a", "--out", str(tmp_path / "x.mp4"), "--hero", "h"]) == 2
    assert "--audio" in capsys.readouterr().err


def test_the_command_renders_muxes_and_measures_with_fakes(tmp_path, monkeypatch):
    from tests.stage.test_stage_offline import make_clip
    from stage import app, server
    for mod, name in ((app, "start_server"), (app, "GlfwBackend"), (server, "Server"), (app, "AudioInput")):
        if hasattr(mod, name):
            monkeypatch.setattr(mod, name, lambda *a, **k: pytest.fail(f"{name} must not be used offline"))
    root = tmp_path / "lib"
    for n in ("hero-19b", "a-4b", "b-4b"):
        make_clip(root, n, beats=19 if n.startswith("hero") else 4)
    monkeypatch.setattr(off, "live_stage", lambda state: None)
    out = tmp_path / "mv.mp4"
    sinks, muxed, measured = [], [], []

    def sink(ffmpeg, path, size, fps):
        s = ListSink()
        s.closed = False
        s.close = lambda: setattr(s, "closed", True)
        sinks.append(s)
        return s

    def fake_mux(ffmpeg, video, wav, dst):
        muxed.append((video, wav, dst))
        dst.write_bytes(b"mp4")

    def fake_measure(path, ffmpeg, bpm, down, fps):
        measured.append((bpm, down, fps))
        return dict(reactivity=dict(r=0.5, shuffled_mean=0.0, shuffled_p99=0.1, passed=True),
                    sync=dict(onsets=10, matched=10, median_frames=0, passed=True), verdict="")
    deps = dict(asker=FakeAsk(), ffmpeg="ffmpeg", decode=lambda path, ffmpeg: click_track(6.0, 120.0, 0.5),
                renderer=lambda library, size, clock, flash_limit=None: PlanRenderer(clock), sink=sink, mux=fake_mux,
                check=lambda path, ffmpeg: dict(frames=240, repeated=0, pct=0.0, longest=0, leading_black=0),
                measure=fake_measure)
    code = off.main(["--clips", "a-4b,b-4b", "--out", str(out), "--library", str(root), "--seconds", "12", "--fps", "20",
                     "--seed", "1", "--audio", "song.wav", "--bpm", "120", "--downbeat", "0.5", "--loop-audio-beats", "8",
                     "--hero", "hero-19b", "--hero-every", "2", "--cut-bars", "1"], deps=deps)
    assert code == 0
    assert len(sinks[0].frames) == 240 and sinks[0].closed
    video, wav, dst = muxed[0]
    assert dst == out and not video.exists()
    with wave.open(str(wav)) as w:
        assert w.getnframes() == 12 * SR
    side = json.loads(out.with_suffix(".av.json").read_text())
    assert side["bpm"] == 120 and side["downbeat"] == 0.5 and side["flash_limit"] is False
    assert side["slots"][0] == [0, True] and side["slots"][-1][1] is True
    assert measured == [(120.0, 0.5, 20.0)]


def test_lookahead_schedule_reaches_the_reactor_unless_switched_off(tmp_path):
    import numpy as np
    from stage import offline as off
    from stage.offline_audio import BeatGrid, MusicVideo
    from stage import library as _lib  # noqa: F401
    o = off.parse_args(["--offline", "--clips", "a", "--out", "o.mp4", "--audio", "x.wav", "--lookahead", "off"])
    assert o.lookahead == "off" and off.parse_args(["--offline", "--clips", "a", "--out", "o.mp4"]).lookahead is None
    x = np.zeros(48000 * 2, np.float32)
    for k in range(4):                                         # a click-ish kick every half second
        t = np.arange(4800) / 48000.0
        x[int(k * 0.5 * 48000):][:4800] += 0.8 * np.sin(2 * np.pi * 55 * t) * np.exp(-t * 30)
    from stage.clock import Clock  # noqa: F401
    clock = off.FixedStepClock(60)
    for la, want in (("auto", True), ("off", False)):
        mv = MusicVideo(tmp_path / "lib", tmp_path / f"st_{la}", clock, x, 48000, BeatGrid(120.0, 0.0), lookahead=la)
        try:
            assert (mv.engine.reactor._sched is not None) is want
        finally:
            mv.close()


def test_footage_pulse_and_kick_grid_flags_reach_the_reactor_and_the_schedule(tmp_path):
    import numpy as np
    from stage import offline as off
    from stage import reactivity as rx
    from stage.offline_audio import BeatGrid, MusicVideo
    base = ["--offline", "--clips", "a", "--out", "o.mp4", "--audio", "x.wav"]
    o = off.parse_args(base + ["--footage-pulse", "strong", "--kick-grid", "off"])
    assert o.footage_pulse == "strong" and o.kick_grid == "off"
    d = off.parse_args(base)
    assert d.footage_pulse is None and d.kick_grid is None
    with pytest.raises(SystemExit):
        off.parse_args(base + ["--footage-pulse", "loud"])
    x = np.zeros(48000 * 2, np.float32)
    clock = off.FixedStepClock(60)
    for mode, amt in (("off", 0.0), ("subtle", rx.FOOTAGE_PULSE["subtle"]), ("strong", rx.FOOTAGE_PULSE["strong"])):
        mv = MusicVideo(tmp_path / "lib", tmp_path / f"st_{mode}", clock, x, 48000, BeatGrid(120.0, 0.0), footage_pulse=mode)
        try:
            assert mv.engine.reactor._pulse_amt == amt
        finally:
            mv.close()
    mv = MusicVideo(tmp_path / "lib", tmp_path / "st_def", clock, x, 48000, BeatGrid(120.0, 0.0))
    try:
        from stage.offline_audio import DEFAULT_FOOTAGE_PULSE
        assert mv.engine.reactor._pulse_amt == rx.FOOTAGE_PULSE[DEFAULT_FOOTAGE_PULSE]
    finally:
        mv.close()
