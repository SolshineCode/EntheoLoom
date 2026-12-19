"""stage.offline: the offline (non-real-time) render for recorded demos. Never live.

GL is faked here; tests/stage/test_stage_offline_gl.py (skipped without a GPU) renders for real."""
import inspect
import random
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from loopkit import library as lk_lib
from loopkit import sidecar as lk_sc
from stage import demo_pilot as dp
from stage import offline as off
from stage.clock import Clock

ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------------ helpers
def make_clip(root, slug, beats=4, frames=48):
    p = lk_lib.clip_paths(root, slug)
    p.dir.mkdir(parents=True, exist_ok=True)
    p.video.write_bytes(b"not really a video")
    p.thumbnail.write_bytes(b"not really a jpeg")
    data = lk_sc.new_sidecar(video=p.video_name, width=64, height=48, fps={"num": 24, "den": 1}, frames=frames,
                             beats=beats, codec="hap", tags=["x"], thumbnail=p.thumbnail_name, id=str(uuid.uuid4()),
                             palette=["#112233"], provenance={"program": "loopkit.ingest", "source_name": None})
    lk_sc.save(p.sidecar, data)


class PlanRenderer:
    """Fake GL: the 'picture' is what the plan asks to draw; records the dt and frame time of every call."""

    def __init__(self, clock, slow=0.0):
        self.clock, self.slow, self.calls = clock, slow, []

    def __call__(self, plan, dt):
        if self.slow:
            time.sleep(random.random() * self.slow)        # a slow, uneven machine
        draws = tuple((d.get("clip_id"), d.get("frame")) for layer in plan.get("layers") or () for d in layer.get("draws") or ())
        self.calls.append((self.clock(), dt, draws, round(float(plan.get("beat", 0.0)), 9)))
        return draws

    def close(self):
        pass


class ListSink:
    def __init__(self):
        self.frames, self.closed = [], False

    def write(self, frame):
        self.frames.append(frame)

    def close(self):
        self.closed = True


class FakeEngine:
    def __init__(self, clock):
        self.clock, self.seen = clock, []

    def frame(self, dt):
        self.seen.append((self.clock(), dt))
        return dict(beat=0.0, layers=[])


# ------------------------------------------------------------------------------------------------ the clock
def test_fixed_step_clock_steps_exactly_one_frame_and_never_drifts():
    c = off.FixedStepClock(30)
    t0 = c()
    assert c.dt == pytest.approx(1 / 30)
    for _ in range(30 * 3600):                                   # an hour of frames
        c.step()
    assert c() - t0 == 3600.0 and c.frame == 30 * 3600


def test_fixed_step_clock_does_not_read_the_wall_clock(monkeypatch):
    c = off.FixedStepClock(25)
    a = c()
    monkeypatch.setattr(time, "monotonic", lambda: 1e9)
    monkeypatch.setattr(time, "perf_counter", lambda: 1e9)
    time.sleep(0.01)
    assert c() == a
    c.step()
    assert c() == a + 1 / 25


def test_fixed_step_clock_rejects_a_bad_rate():
    for bad in (0, -1, float("nan"), 1000):
        with pytest.raises(ValueError):
            off.FixedStepClock(bad)


# ------------------------------------------------------------------------------------------------ the frame loop
def test_a_frame_is_engine_then_render_then_write_then_one_step():
    c = off.FixedStepClock(10)
    eng, r, sink = FakeEngine(c), PlanRenderer(c), ListSink()
    o = off.OfflineRender(eng, r, sink, c)
    t0 = c()
    o.advance(1.0)
    assert len(sink.frames) == 10 and o.frames_written == 10
    assert [t for t, _ in eng.seen] == [t0 + k / 10 for k in range(10)]   # each frame's own time, exactly
    assert all(dt == pytest.approx(0.1) for _, dt in eng.seen)
    assert [call[1] for call in r.calls] == [c.dt] * 10                     # the renderer gets the same fixed step


def test_many_short_advances_add_up_with_no_rounding_drift():
    c = off.FixedStepClock(30)
    o = off.OfflineRender(FakeEngine(c), PlanRenderer(c), ListSink(), c)
    for _ in range(300):
        o.advance(0.0123)                                        # not a whole number of frames each time
    assert o.frames_rendered == round(300 * 0.0123 * 30)


def test_advance_of_zero_or_less_renders_nothing():
    c = off.FixedStepClock(30)
    o = off.OfflineRender(FakeEngine(c), PlanRenderer(c), ListSink(), c)
    o.advance(0.0)
    o.advance(-2.0)
    assert o.frames_rendered == 0


def test_pre_roll_frames_are_rendered_but_not_written():
    c = off.FixedStepClock(10)
    sink = ListSink()
    o = off.OfflineRender(FakeEngine(c), PlanRenderer(c), sink, c, recording=False)
    o.advance(0.5)
    o.recording = True
    o.advance(0.5)
    assert o.frames_rendered == 10 and len(sink.frames) == 5


def test_writing_stops_at_the_frame_limit_while_the_engine_keeps_time():
    c = off.FixedStepClock(10)
    eng, r, sink = FakeEngine(c), PlanRenderer(c), ListSink()
    o = off.OfflineRender(eng, r, sink, c, limit=7)
    o.advance(1.0)
    assert len(sink.frames) == 7 and len(r.calls) == 7 and len(eng.seen) == 10 and o.done
    o.finish()                                                   # nothing more to write
    assert len(sink.frames) == 7


def test_finish_renders_up_to_the_limit_exactly():
    c = off.FixedStepClock(10)
    sink = ListSink()
    o = off.OfflineRender(FakeEngine(c), PlanRenderer(c), sink, c, limit=25)
    o.advance(0.3)
    o.finish()
    assert len(sink.frames) == 25


# ------------------------------------------------------------------------------------------------ the engine, for real
@pytest.fixture
def lib(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    for s in ("alpha-4b", "beta-4b", "gamma-4b"):
        make_clip(root, s)
    return root


def _engine(lib, tmp_path, clock):
    from stage import engine as se
    from stage import library as sl
    library = sl.Library(lib)
    library.rescan()
    eng = se.Engine(lib, tmp_path / f"state-{uuid.uuid4().hex[:6]}", now=clock, library=library)
    return eng, library


def test_the_beat_follows_frame_time_however_slow_the_machine(lib, tmp_path):
    beats = []
    for slow in (0.0, 0.01):
        c = off.FixedStepClock(30)
        eng, library = _engine(lib, tmp_path, c)
        r = PlanRenderer(c, slow=slow)
        try:
            off.OfflineRender(eng, r, ListSink(), c).advance(1.0)
        finally:
            eng.close()
            library.close()
        beats.append([call[3] for call in r.calls])
    assert beats[0] == beats[1]
    assert beats[0][-1] - beats[0][0] == pytest.approx(29 / 30 * 2.0, abs=1e-6)   # 120 bpm: two beats a second


def test_engine_packet_reports_the_offline_frame_rate(lib, tmp_path):
    c = off.FixedStepClock(30)
    eng, library = _engine(lib, tmp_path, c)
    try:
        off.OfflineRender(eng, PlanRenderer(c), ListSink(), c).advance(2.0)
        assert eng.live()["fps"] == pytest.approx(30.0, rel=1e-3)
    finally:
        eng.close()
        library.close()


class SlowModel:
    """A model that takes real time to answer, and notes what the offline render looked like while it was asked."""

    def __init__(self, render, clock, delay=0.02):
        self.render, self.clock, self.delay, self.asked = render, clock, delay, []

    def __call__(self, prompt, strict=False):
        before = (self.clock(), self.render.frames_rendered)
        time.sleep(self.delay)
        self.asked.append((before, (self.clock(), self.render.frames_rendered)))
        return "1"


def _offline_demo(lib, tmp_path, seconds=6.0, fps=10, slow_model=0.0, slow_render=0.0, seed=3):
    c = off.FixedStepClock(fps)
    eng, library = _engine(lib, tmp_path, c)
    r, sink = PlanRenderer(c, slow=slow_render), ListSink()
    try:
        render = off.OfflineRender(eng, r, sink, c, recording=False, limit=round(seconds * fps))
        model = SlowModel(render, c, delay=slow_model)
        lines = []
        rep = off.drive_pilot(eng, library, render, c, model, required=["alpha-4b", "beta-4b"], extras=["gamma-4b"],
                              seconds=seconds, rng=random.Random(seed), log=lines.append)
    finally:
        eng.close()
        library.close()
    return SimpleNamespace(report=rep, sink=sink, renderer=r, model=model, lines=lines, clock=c)


def test_a_whole_offline_demo_writes_exactly_seconds_times_fps_frames(lib, tmp_path):
    d = _offline_demo(lib, tmp_path, seconds=6.0, fps=10)
    assert len(d.sink.frames) == 60
    assert d.report.ok, d.report.missing                       # every required clip played and was confirmed


def test_model_calls_happen_between_frames_with_the_clock_paused(lib, tmp_path):
    d = _offline_demo(lib, tmp_path, slow_model=0.03)
    assert d.model.asked
    for before, after in d.model.asked:
        assert before == after                                 # no frame rendered, no time passed while it thought


def test_offline_demo_is_identical_on_a_fast_and_a_slow_machine(lib, tmp_path):
    fast = _offline_demo(lib, tmp_path, seed=7)
    slow = _offline_demo(lib, tmp_path, seed=7, slow_model=0.03, slow_render=0.004)
    assert fast.sink.frames == slow.sink.frames
    assert [r[:3] for r in fast.renderer.calls] == [r[:3] for r in slow.renderer.calls]


def test_the_pilot_ticks_on_frame_time(lib, tmp_path):
    d = _offline_demo(lib, tmp_path, seconds=6.0, fps=10)
    import json
    ticks = [json.loads(x) for x in d.lines if json.loads(x).get("tick")]
    assert len(ticks) == 2 + 1 + 3                             # one per clip, plus the spare ones, as in real time


def test_clip_playheads_advance_every_frame_once_playing(lib, tmp_path):
    d = _offline_demo(lib, tmp_path, seconds=6.0, fps=10)
    seq = [dict(draws) for _, _, draws, _ in d.renderer.calls]
    pairs = [(a, b) for a, b in zip(seq, seq[1:]) if a and set(a) == set(b)]
    assert len(pairs) > 20
    assert all(a[k] != b[k] for a, b in pairs for k in a)      # no frame shows a clip's picture twice (no repeat)


# ------------------------------------------------------------------------------------------------ the GL renderer (faked)
class FakeCache:
    def __init__(self, frames=4, fail=()):
        self.frames, self.fail, self.ready, self.wanted, self.pinned, self.services = frames, set(fail), {}, [], None, 0

    def want(self, cid, path):
        self.wanted.append((cid, path))
        self.ready.setdefault(cid, 0)

    def pin(self, ids):
        self.pinned = set(ids)

    def service(self):
        self.services += 1
        for k in self.ready:
            self.ready[k] = min(self.frames, self.ready[k] + 1)    # one frame uploaded per service

    def status(self, cid):
        if cid in self.fail:
            return SimpleNamespace(state="failed", error="broken file", frames_ready=0, frames=0)
        if cid not in self.ready:
            return None
        n = self.ready[cid]
        return SimpleNamespace(state="ready" if n == self.frames else "loading", error=None, frames_ready=n, frames=self.frames)

    def release(self):
        pass


class FakeComp:
    def __init__(self, cache):
        self.cache, self.limit, self.renders = cache, [], []
        self._models = SimpleNamespace(_clock=time.monotonic)

    def set_flash_limit(self, on):
        self.limit.append(on)

    def render(self, plan, target=None, dt=None):
        self.renders.append((plan, dt, {k: v for k, v in self.cache.ready.items()}))

    def stats(self):
        return {"models": {"loading": 0}}

    def release(self):
        pass


class FakeFbo:
    size = (4, 2)

    def read(self, components=4):
        return bytes(range(32))

    def release(self):
        pass


def _gl(cache, clock, flash_limit=False):
    comp = FakeComp(cache)
    return off.GLRenderer(None, (4, 2), clock, parts=dict(ctx=None, cache=cache, comp=comp, fbo=FakeFbo(), tex=None,
                                                         loader=None, paths={"c1": "c1.mov", "c2": "c2.mov"}),
                          flash_limit=flash_limit), comp


def plan_with(*ids):
    return dict(beat=0.0, master=1.0, layers=[dict(draws=[dict(clip_id=i, frame=0, opacity=1.0) for i in ids])], preview=[])


def test_gl_renderer_loads_every_clip_completely_before_drawing():
    cache, c = FakeCache(frames=5), off.FixedStepClock(30)
    r, comp = _gl(cache, c)
    r(plan_with("c1", "c2"), c.dt)
    assert set(cache.wanted) == {("c1", "c1.mov"), ("c2", "c2.mov")} and cache.pinned == {"c1", "c2"}
    assert comp.renders[0][2] == {"c1": 5, "c2": 5}            # drawn only once every frame of both is in VRAM


def test_gl_renderer_sets_the_opt_in_flash_limiter_every_frame_and_passes_the_fixed_step():
    cache, c = FakeCache(), off.FixedStepClock(24)
    r, comp = _gl(cache, c)
    for _ in range(3):
        r(plan_with("c1"), c.dt)
    assert comp.limit == [False, False, False] and [x[1] for x in comp.renders] == [c.dt] * 3      # opt-in: off
    r, comp = _gl(cache, c, flash_limit=True)
    r(plan_with("c1"), c.dt)
    assert comp.limit == [True]
    rule = iter([False, True])
    r, comp = _gl(cache, c, flash_limit=lambda: next(rule))            # the engine's rule, asked every frame
    r(plan_with("c1"), c.dt)
    r(plan_with("c1"), c.dt)
    assert comp.limit == [False, True]


def test_the_flash_limit_option_is_off_unless_asked():
    base = ["--clips", "a", "--out", "x.mp4"]
    assert off.parse_args(base).flash_limit is False
    assert off.parse_args(base + ["--flash-limit"]).flash_limit is True


def test_gl_renderer_gives_the_3d_models_the_frame_clock():
    cache, c = FakeCache(), off.FixedStepClock(30)
    r, comp = _gl(cache, c)
    assert comp._models._clock is c


def test_gl_renderer_returns_a_top_down_rgb_frame():
    cache, c = FakeCache(), off.FixedStepClock(30)
    r, _ = _gl(cache, c)
    f = r(plan_with(), c.dt)
    raw = np.arange(32, dtype=np.uint8).reshape(2, 4, 4)
    assert f.shape == (2, 4, 3) and (f == raw[::-1][..., :3]).all()


def test_gl_renderer_stops_on_a_clip_that_fails_or_has_no_file():
    cache, c = FakeCache(fail={"c1"}), off.FixedStepClock(30)
    r, comp = _gl(cache, c)
    with pytest.raises(off.OfflineError, match="c1"):
        r(plan_with("c1"), c.dt)
    with pytest.raises(off.OfflineError, match="unknown"):
        r(plan_with("unknown"), c.dt)
    assert comp.renders == []


def test_gl_renderer_gives_up_on_a_clip_that_never_finishes_loading():
    cache, c = FakeCache(frames=10 ** 9), off.FixedStepClock(30)
    r, _ = _gl(cache, c)
    r.ready_timeout = 0.05
    with pytest.raises(off.OfflineError, match="load"):
        r(plan_with("c1"), c.dt)


# ------------------------------------------------------------------------------------------------ the encoder
def test_encoder_reads_raw_frames_at_the_fixed_rate_and_writes_no_audio():
    cmd = off.encode_cmd("ffmpeg", "out.mp4", (1280, 720), 30)
    s = " ".join(cmd)
    assert "-f rawvideo" in s and "-pix_fmt rgb24" in s and "-s 1280x720" in s and "-r 30" in s
    assert "-an" in cmd and "-i -" in s and cmd[-1] == "out.mp4"
    assert cmd.count("-i") == 1                                 # one input: the frames, no sound device


def test_sink_writes_each_frame_once_and_closes_the_pipe(tmp_path):
    written = []

    class Proc:
        def __init__(self, cmd, stdin=None, stdout=None, stderr=None):
            self.cmd, self.stdin = cmd, SimpleNamespace(write=written.append, close=lambda: written.append("closed"))
            self.returncode = 0

        def wait(self, timeout=None):
            return 0

    s = off.FfmpegSink("ffmpeg", tmp_path / "o.mp4", (2, 2), 30, popen=Proc)
    s.write(np.zeros((2, 2, 3), np.uint8))
    s.write(np.ones((2, 2, 3), np.uint8))
    s.close()
    assert written[:2] == [bytes(12), bytes([1] * 12)] and written[-1] == "closed" and s.frames == 2


def test_sink_refuses_a_frame_of_the_wrong_size(tmp_path):
    class Proc:
        def __init__(self, *a, **k):
            self.stdin = SimpleNamespace(write=lambda b: None, close=lambda: None)

        def wait(self, timeout=None):
            return 0

    s = off.FfmpegSink("ffmpeg", tmp_path / "o.mp4", (2, 2), 30, popen=Proc)
    with pytest.raises(off.OfflineError):
        s.write(np.zeros((3, 2, 3), np.uint8))


# ------------------------------------------------------------------------------------------------ the safety rules
def _args(tmp_path, *extra):
    return ["--clips", "alpha-4b", "--out", str(tmp_path / "o.mp4"), "--library", str(tmp_path / "lib")] + list(extra)


@pytest.mark.parametrize("flag", ["--headless", "--monitor", "--monitor=1", "--fullscreen", "--host", "--port=8770",
                                  "--windowed", "--hidden"])
def test_offline_refuses_live_output_options_before_anything_starts(tmp_path, capsys, flag, monkeypatch):
    monkeypatch.setattr(off, "_run", lambda *a, **k: pytest.fail("must not start"))
    assert off.main(_args(tmp_path, flag)) == 2
    assert "live" in capsys.readouterr().err.lower()


def test_offline_refuses_when_a_live_stage_plays_in_the_state_folder(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(off, "_run", lambda *a, **k: pytest.fail("must not start"))
    seen = []
    monkeypatch.setattr(off, "live_stage", lambda state: seen.append(Path(state)) or {"pid": 4242})
    assert off.main(_args(tmp_path, "--state", str(tmp_path / "st"))) == 2
    assert seen == [tmp_path / "st"] and "4242" in capsys.readouterr().err


def test_offline_checks_the_default_state_folder_when_none_is_given(tmp_path, monkeypatch):
    from entheoloom import cli
    seen = []
    monkeypatch.setattr(off, "live_stage", lambda state: seen.append(Path(state)) or {"pid": 1})
    off.main(_args(tmp_path))
    assert seen == [cli.default_state()]


def test_live_stage_reads_the_run_note(monkeypatch, tmp_path):
    from entheoloom import cli
    monkeypatch.setattr(cli, "_running", lambda state: ({"pid": 9}, True))
    assert off.live_stage(tmp_path) == {"pid": 9}
    monkeypatch.setattr(cli, "_running", lambda state: (None, False))
    assert off.live_stage(tmp_path) is None


def test_offline_refuses_lean_mode(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(off, "live_stage", lambda state: None)
    monkeypatch.setattr(off, "_run", lambda *a, **k: pytest.fail("must not start"))
    assert off.main(_args(tmp_path, "--lean", "on")) == 2


def test_offline_refuses_with_audio(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(off, "live_stage", lambda state: None)
    monkeypatch.setattr(off, "_run", lambda *a, **k: pytest.fail("must not start"))
    assert off.main(_args(tmp_path, "--with-audio")) == 2
    assert "silent" in capsys.readouterr().err


def test_offline_opens_no_server_window_or_sound(tmp_path, monkeypatch):
    """The whole offline run with fakes for GL, ffmpeg and the model: no panel server, window or capture is made."""
    import stage.app as app
    import stage.server as server
    for mod, name in ((app, "start_server"), (app, "GlfwBackend"), (server, "Server"), (app, "AudioInput")):
        if hasattr(mod, name):
            monkeypatch.setattr(mod, name, lambda *a, **k: pytest.fail(f"{name} must not be used offline"))
    root = tmp_path / "lib"
    root.mkdir()
    for s in ("alpha-4b", "beta-4b"):
        make_clip(root, s)
    monkeypatch.setattr(off, "live_stage", lambda state: None)
    out = tmp_path / "o.mp4"
    sinks = []

    def sink(ffmpeg, path, size, fps):
        s = ListSink()
        sinks.append(s)
        return s

    deps = dict(asker=lambda prompt, strict=False: "1", ffmpeg="ffmpeg",
                renderer=lambda library, size, clock, **kw: PlanRenderer(clock), sink=sink,
                check=lambda path, ffmpeg: dict(frames=40, repeated=0, pct=0.0, longest=0, leading_black=0),
                finish=lambda path, ffmpeg: None)
    code = off.main(["--clips", "alpha-4b,beta-4b", "--out", str(out), "--library", str(root), "--seconds", "4",
                     "--fps", "10", "--seed", "1"], deps=deps)
    assert code == 0 and len(sinks[0].frames) == 40 and sinks[0].closed


# ------------------------------------------------------------------------------------------------ live is unchanged
def test_live_engine_default_clock_is_still_the_wall_clock():
    from stage import engine as se
    assert inspect.signature(se.Engine).parameters["now"].default is time.monotonic
    assert inspect.signature(Clock).parameters["now"].default is time.monotonic


def test_live_app_builds_its_engine_with_the_default_clock():
    src = inspect.getsource(__import__("stage.app", fromlist=["run"]).run)
    line = next(x for x in src.splitlines() if "Engine(" in x)
    assert "now=" not in line and "clock=" not in line


def test_no_live_entry_point_can_select_the_fixed_step_clock():
    from stage import app
    for flag in ("--offline", "--fixed-step", "--fixed-fps"):
        with pytest.raises(SystemExit):
            app.parse_args([flag])
    for f in ("stage/app.py", "stage/server.py", "stage/engine.py", "stage/recorder.py", "stage/mcp_server.py",
              "entheoloom/cli.py"):
        text = (ROOT / f).read_text(encoding="utf-8")
        assert "FixedStepClock" not in text and "stage.offline" not in text and "from . import offline" not in text, f


def test_demo_pilot_without_offline_takes_the_real_time_path(monkeypatch):
    called = []
    monkeypatch.setattr(dp, "run_demo", lambda o: called.append(("realtime", o.offline)) or 0)
    monkeypatch.setattr(off, "main", lambda argv, **k: called.append(("offline", argv)) or 0)
    dp.main(["--clips", "a", "--out", "x.mp4"])
    dp.main(["--clips", "a", "--out", "x.mp4", "--offline"])
    assert called[0] == ("realtime", False) and called[1][0] == "offline" and "--offline" not in called[1][1]


def test_offline_flag_is_listed_in_the_demo_pilot_help(capsys):
    with pytest.raises(SystemExit):
        dp.parse_args(["--help"])
    assert "--offline" in capsys.readouterr().out
