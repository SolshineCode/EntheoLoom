"""The live output watch (stage.quality.OutputWatch): frozen and black output warnings, a fake clock, Lean, the app."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from stage import quality as q

sys.path.insert(0, str(Path(__file__).resolve().parent))


def jpeg(colour=None, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 255, (54, 96, 3), dtype=np.uint8) if colour is None else np.full((54, 96, 3), colour, np.uint8)
    out = io.BytesIO()
    Image.fromarray(a).save(out, "JPEG", quality=70)
    return out.getvalue()


class Fake:
    """The monitor (grab), the session log (emit), the warning line (log) and the show's own freeze switch (paused)."""

    def __init__(self):
        self.pic, self.t, self.paused_on = jpeg(seed=0), 0.0, False
        self.grabs, self.events, self.lines = 0, [], []
        self.n = 0

    def grab(self):
        self.grabs += 1
        return (self.pic, 0.2) if self.pic is not None else None

    def emit(self, kind, who=None, **f):
        self.events.append((kind, f))

    def watch(self, **kw):
        return q.OutputWatch(self.grab, emit=self.emit, log=self.lines.append, paused=lambda: self.paused_on,
                             clock=lambda: self.t, thread=False, **kw)

    def run(self, w, seconds, moving=True, step=1.0):
        end = self.t + seconds
        while self.t < end:
            self.t += step
            if moving is True:
                self.n += 1
                self.pic = jpeg(seed=self.n)
            w.step()


def test_a_moving_show_gives_no_warning_and_samples_every_n_seconds():
    f = Fake()
    w = f.watch(every=10.0)
    f.run(w, 100)
    assert w.status()["state"] == "ok" and not f.events and not f.lines
    assert 9 <= f.grabs <= 11                          # one look every 10 s, not every frame
    assert w.status()["samples"] <= q.WATCH_WINDOW       # a short rolling window


def test_frozen_output_warns_once_in_the_status_the_log_and_the_session_log():
    f = Fake()
    w = f.watch(every=10.0, frozen_after=30.0)
    f.run(w, 30)
    f.run(w, 35, moving=False)
    st = w.status()
    assert st["state"] == "frozen" and "frozen" in st["warning"]
    assert [e for e in f.events if e[0] == "output_check"][0][1]["problem"] == "frozen"
    assert len(f.lines) == 1
    f.run(w, 60, moving=False)
    assert len([e for e in f.events if e[1].get("problem") == "frozen"]) == 1      # once per episode
    f.run(w, 30)
    assert w.status()["state"] == "ok"
    assert any(e[1].get("problem") == "ok" for e in f.events)                      # and when it moves again


def test_black_output_warns_as_black_not_frozen():
    f = Fake()
    w = f.watch(every=10.0, black_after=20.0)
    f.run(w, 20)
    f.pic = jpeg((0, 0, 0))
    f.run(w, 40, moving=False)
    assert w.status()["state"] == "black"
    probs = [e[1]["problem"] for e in f.events if e[0] == "output_check"]
    assert probs == ["black"]


def test_a_short_still_moment_is_not_a_warning():
    f = Fake()
    w = f.watch(every=10.0, frozen_after=30.0)
    f.run(w, 30)
    f.run(w, 15, moving=False)
    f.run(w, 30)
    assert not f.events


def test_freeze_or_blackout_by_the_operator_is_not_a_warning():
    f = Fake()
    w = f.watch(every=10.0)
    f.run(w, 20)
    f.paused_on = True
    f.pic = jpeg((0, 0, 0))
    f.run(w, 120, moving=False)
    assert not f.events and w.status()["state"] == "paused"


def test_no_picture_or_a_failing_grab_never_raises():
    f = Fake()
    f.pic = None
    w = f.watch(every=10.0)
    f.run(w, 50, moving=None)
    assert w.status()["state"] == "waiting"

    def boom():
        raise RuntimeError("gone")
    w = q.OutputWatch(boom, clock=lambda: f.t, thread=False)
    f.run(w, 50, moving=None)
    assert w.status()["state"] == "waiting"


def test_the_thread_runs_off_the_caller_and_stops(monkeypatch):
    calls = []
    w = q.OutputWatch(lambda: calls.append(1), every=0.05)
    try:
        import time
        time.sleep(0.4)
    finally:
        w.close()
    assert calls and not w._thread.is_alive()


# ---------------------------------------------------------------- the app: on by default, off in Lean or by setting
from stage import app  # noqa: E402
from stage.lean.profile import PRESETS  # noqa: E402


class Eng:
    def __init__(self, saved=None):
        self.settings = {} if saved is None else saved
        self.monitor_jpeg_at = lambda name: None
        self.obs = None
        self.submitted = []

    def safety_state(self):
        return dict(blackout=False, frozen=False)

    def submit(self, cmd, *a, **k):
        self.submitted.append(cmd)


def args(*more):
    return app.parse_args(["--hidden", "--no-browser", *more])


def test_it_starts_for_a_normal_show_and_never_sends_a_command():
    e = Eng()
    w = app.make_output_watch(e, args(), PRESETS["off"])
    try:
        assert w is not None and e.output_watch is w
        w.step()
        assert e.submitted == []
    finally:
        w.close()


def test_lean_mode_switches_it_off():
    e = Eng()
    assert app.make_output_watch(e, args(), PRESETS["venue11"]) is None
    assert getattr(e, "output_watch", None) is None


def test_the_setting_and_the_command_line_switch_it_off():
    assert app.make_output_watch(Eng({"output_check": False}), args(), PRESETS["off"]) is None
    assert app.make_output_watch(Eng(), args("--output-check", "off"), PRESETS["off"]) is None
    w = app.make_output_watch(Eng({"output_check": False}), args("--output-check", "on"), PRESETS["off"])
    assert w is not None
    w.close()


def test_a_renderer_without_monitor_pictures_has_no_watch():
    e = Eng()
    e.monitor_jpeg_at = None
    assert app.make_output_watch(e, args(), PRESETS["off"]) is None


def test_settings_accept_the_switch():
    from stage import settings
    assert settings.CLEAN["output_check"](False) is False
    with pytest.raises(ValueError):
        settings.CLEAN["output_check"]("no")


def test_the_live_packet_carries_the_watch_status(tmp_path):
    from test_stage_obs import Analyzer, T
    from stage import engine as se
    from stage.clock import Clock
    now = T()
    eng = se.Engine(tmp_path / "lib", tmp_path / "state", analyzer=Analyzer(), clock=Clock(now=now), now=now)
    try:
        eng.frame(1 / 60)
        assert eng.live()["output_check"] is None
        eng.output_watch = q.OutputWatch(lambda: None, thread=False)
        eng.frame(1 / 60)
        assert eng.live()["output_check"]["state"] == "waiting"
    finally:
        eng.close()


def test_the_panel_shows_a_badge_for_it():
    js = (Path(__file__).resolve().parents[2] / "stage" / "panel" / "status.js").read_text(encoding="utf-8")
    assert "output_check" in js and "FROZEN?" in js and "BLACK?" in js
